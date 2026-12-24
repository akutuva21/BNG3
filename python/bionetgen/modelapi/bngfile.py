import glob
import os
import re
import shutil
import tempfile
from typing import List, Optional

from bionetgen.core.exc import BNGFileError
from bionetgen.core.utils.utils import find_BNG_path, run_command, ActionList

_ACTION_CHUNK = re.compile(
    r"""(?P<quoted>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(?P<comment>\#.*)|\s+"""
)


def _compact_action(text: str, *, keep_comment: bool = False) -> str:
    """Remove unquoted spacing without changing the contents of action values."""
    return _ACTION_CHUNK.sub(
        lambda chunk: (
            chunk[0]
            if chunk["quoted"] is not None or (keep_comment and chunk["comment"])
            else ""
        ),
        text,
    )


def _default_bng_path():
    try:
        from bionetgen.core.defaults import BNGDefaults

        return BNGDefaults().bng_path
    except Exception:
        return None


def_bng_path = _default_bng_path()


def _is_numeric_literal(text: str) -> bool:
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


def _compact_bngl_expr(text: str) -> str:
    return re.sub(r"\s+", "", str(text).strip())


def _read_bngl_text(path) -> str:
    """Read a BNGL file as UTF-8, falling back to CP1252 for legacy comments."""
    with open(path, "rb") as handle:
        raw = handle.read()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _split_top_level_call_args(rate_text: str) -> Optional[List[str]]:
    text = str(rate_text).strip()
    open_idx = text.find("(")
    if open_idx < 0 or not text.endswith(")"):
        return None
    inner = text[open_idx + 1 : -1]
    args: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(inner):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(inner[start:idx].strip())
            start = idx + 1
    args.append(inner[start:].strip())
    return args


def _preserve_symbolic_xml_expressions(xml_content: str, cpp_model) -> str:
    """Restore symbolic seed amounts and rule rate expressions in BNG-XML.

    ``cpp.io.write_xml_string`` evaluates seed amounts and compound elementary
    rate expressions to numeric literals for NFsim compatibility. When loading
    into ``bngmodel``, preserving the authored symbolic expressions ensures
    subsequent ``bm.parameters[...]`` edits propagate cleanly.
    """
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return xml_content

    if root.tag.startswith("{"):
        ns = root.tag[1:].split("}", 1)[0]
        ET.register_namespace("", ns)

    def _local_tag(elem) -> str:
        return elem.tag.rsplit("}", 1)[-1]

    model_elem = None
    for child in root:
        if _local_tag(child) == "model":
            model_elem = child
            break
    if model_elem is None:
        return xml_content

    modified = False

    # 1. Preserve symbolic seed species concentration expressions.
    seed_exprs: dict[str, str] = {}
    for idx, seed in enumerate(getattr(cpp_model, "seed_species", []), start=1):
        expr = seed.amount.to_string().strip()
        if expr and not _is_numeric_literal(expr):
            seed_exprs[f"S{idx}"] = _compact_bngl_expr(expr)

    if seed_exprs:
        for child in model_elem:
            if _local_tag(child) == "ListOfSpecies":
                for sp_elem in child:
                    if _local_tag(sp_elem) == "Species":
                        sid = sp_elem.get("id", "")
                        if sid in seed_exprs:
                            sp_elem.set("concentration", seed_exprs[sid])
                            modified = True

    # 2. Preserve symbolic rule rate expressions when XmlWriter flattened them.
    rule_rates: dict[str, str] = {}
    for idx, rule in enumerate(getattr(cpp_model, "reaction_rules", []), start=1):
        rates = list(getattr(rule, "rates", []))
        if rates:
            rule_rates[f"RR{idx}"] = str(rates[0]).strip()
        if getattr(rule, "is_bidirectional", False) and len(rates) > 1:
            rule_rates[f"RR{idx}r"] = str(rates[1]).strip()

    if rule_rates:
        for child in model_elem:
            if _local_tag(child) == "ListOfReactionRules":
                for rr_elem in child:
                    if _local_tag(rr_elem) != "ReactionRule":
                        continue
                    rr_id = rr_elem.get("id", "")
                    raw_rate = rule_rates.get(rr_id)
                    if not raw_rate or _is_numeric_literal(raw_rate):
                        continue
                    rate_law = None
                    for sub in rr_elem:
                        if _local_tag(sub) == "RateLaw":
                            rate_law = sub
                            break
                    if rate_law is None:
                        continue
                    rate_type = rate_law.get("type", "")
                    if rate_type == "Ele":
                        rc_elems = [
                            rc
                            for sub in rate_law
                            if _local_tag(sub) == "ListOfRateConstants"
                            for rc in sub
                            if _local_tag(rc) == "RateConstant"
                        ]
                        if len(rc_elems) == 1:
                            rc_elems[0].set("value", _compact_bngl_expr(raw_rate))
                            modified = True
                    elif rate_type in {"MM", "Sat", "Hill", "Arrhenius"}:
                        args = _split_top_level_call_args(raw_rate)
                        rc_elems = [
                            rc
                            for sub in rate_law
                            if _local_tag(sub) == "ListOfRateConstants"
                            for rc in sub
                            if _local_tag(rc) == "RateConstant"
                        ]
                        if args is not None and len(args) == len(rc_elems):
                            for rc_elem, arg_expr in zip(rc_elems, args):
                                if arg_expr and not _is_numeric_literal(arg_expr):
                                    rc_elem.set("value", _compact_bngl_expr(arg_expr))
                                    modified = True

    if not modified:
        return xml_content
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


class BNGFile:
    """
    File object designed to deal with .bngl file manipulations.

    Usage: BNGFile(bngl_path)
           BNGFile(bngl_path, BNGPATH)

    Attributes
    ----------
    path : str
        path to the file the object needs to deal with
    _action_list : list[str]
        list of acceptible actions
    BNGPATH : str
        optional path to bng folder that contains BNG2.pl
    bngexec : str
        path to BNG2.pl

    Methods
    -------
    generate_xml(xml_file, model_file=None) : bool
        takes the given BNGL file and generates a BNG-XML from it
    strip_actions(model_path, folder) : str
        deletes actions from a given BNGL file
    write_xml(open_file, xml_type="bngxml", bngl_str=None) : bool
        given a bngl file or a string, writes an SBML or BNG-XML from it
    """

    def __init__(
        self, path, BNGPATH=def_bng_path, generate_network=False, suppress=True
    ) -> None:
        self.path = path
        self.generate_network = generate_network
        self.suppress = suppress
        AList = ActionList()
        self._action_list = [i + "(" for i in AList.possible_types]
        BNGPATH, bngexec = find_BNG_path(BNGPATH)
        self.BNGPATH = BNGPATH
        self.bngexec = bngexec
        self.parsed_actions = []
        self.parsed_protocol_actions = []

    def generate_xml(self, xml_file, model_file=None) -> bool:
        """
        generates an BNG-XML file from a given model file. Defaults
        to self.path if model_file is not given
        """
        if model_file is None:
            model_file = self.path
        cur_dir = os.getcwd()
        # temporary folder to work in
        temp_folder = tempfile.mkdtemp(prefix="pybng_")
        try:
            # make a stripped copy without actions in the folder
            stripped_bngl = self.strip_actions(model_file, temp_folder)

            # The legacy model API consumes BNG-XML, but the canonical BNG3
            # parser can produce that representation without invoking Perl.
            # Keep the stripped copy so parsed_actions retains its historical
            # behavior for the caller.
            try:
                from bionetgen import _bionetgen_cpp as cpp
            except ImportError:
                cpp = None
            if cpp is not None:
                cpp_model = cpp.parse_file(stripped_bngl)
                if not cpp_model.model_name:
                    cpp_model.set_model_name(
                        os.path.splitext(os.path.basename(model_file))[0]
                    )
                try:
                    content = cpp.io.write_xml_string(cpp_model)
                except RuntimeError as e:
                    msg = str(e)
                    if (
                        "delay" in msg.lower()
                        and "not supported by bng-xml export" in msg.lower()
                    ):
                        content = cpp.io.write_xml_string_structural(cpp_model)
                    else:
                        raise
                content = _preserve_symbolic_xml_expressions(content, cpp_model)
                try:
                    xml_file.seek(0)
                    xml_file.truncate(0)
                except (AttributeError, OSError):
                    pass
                xml_file.write(content)
                xml_file.seek(0)
                return True

            # run with --xml
            os.chdir(temp_folder)
            # If BNG2.pl is not available, fall back to a minimal in-Python XML
            # representation so that the rest of the library can still function.
            if self.bngexec is None:
                return self._generate_minimal_xml(xml_file, stripped_bngl)

            # TODO: take stdout option from app instead
            rc, _ = run_command(
                ["perl", self.bngexec, "--xml", stripped_bngl], suppress=self.suppress
            )
            if rc != 0:
                return False

            # we should now have the XML file
            path, model_name = os.path.split(stripped_bngl)
            model_name = model_name.replace(".bngl", "")
            written_xml_file = model_name + ".xml"
            xml_path = os.path.join(temp_folder, written_xml_file)
            if not os.path.exists(xml_path):
                candidates = glob.glob(os.path.join(temp_folder, "*.xml"))
                if candidates:
                    preferred = [
                        c
                        for c in candidates
                        if os.path.basename(c).startswith(model_name)
                    ]
                    xml_path = preferred[0] if preferred else candidates[0]
            if not os.path.exists(xml_path):
                return False
            with open(xml_path, "r", encoding="UTF-8") as f:
                content = f.read()
                xml_file.write(content)
            # since this is an open file, to read it later
            # we need to go back to the beginning
            xml_file.seek(0)
            return True
        finally:
            os.chdir(cur_dir)
            try:
                shutil.rmtree(temp_folder)
            except Exception:
                pass

    def _generate_minimal_xml(self, xml_file, stripped_bngl) -> bool:
        """Generate a minimal BNG-XML representation when BNG2.pl is unavailable.

        This is intended to make the library usable for basic BNGL model loading
        even when BioNetGen is not installed. The output is a bare-bones XML
        structure that satisfies the expectations of the model parser.
        """
        model_name = os.path.splitext(os.path.basename(stripped_bngl))[0]
        xml = f"""<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<sbml>
  <model id=\"{model_name}\">
    <ListOfParameters/>
    <ListOfObservables/>
    <ListOfCompartments/>
    <ListOfMoleculeTypes/>
    <ListOfSpecies/>
    <ListOfReactionRules/>
    <ListOfFunctions/>
    <ListOfEnergyPatterns/>
    <ListOfPopulationMaps/>
  </model>
</sbml>
"""
        xml_file.write(xml)
        xml_file.seek(0)
        return True

    def strip_actions(self, model_path, folder) -> str:
        """
        Strips actions from a BNGL file and makes a copy
        into the given folder
        """
        # Get model name and setup path stuff
        path, model_file = os.path.split(model_path)
        # open model and strip actions
        mstr = _read_bngl_text(model_path)
        # Collapse `\`+newline live-line continuations so the action parser
        # sees the same logical lines as BNG2.pl. A marker at or after a
        # `#` is part of the comment (BNG2.pl does not continue from it), so
        # it must be left alone; otherwise the following physical line --
        # often a live definition -- is glued into the comment and lost.
        # Trailing whitespace between the `\` and the newline is tolerated,
        # matching the pinned PyBioNetGen 28bf351 / BNG2.pl behavior.
        mstr = re.sub(r"^([^#\n]*)\\[ \t]*\n", r"\1", mstr, flags=re.MULTILINE)
        mlines = mstr.split("\n")

        stripped_lines = []
        self.parsed_actions = []
        self.parsed_protocol_actions = []
        in_protocol = False
        for line in mlines:
            if re.match(r"\s*begin\s+protocol\b", line, flags=re.IGNORECASE):
                in_protocol = True
                continue
            if re.match(r"\s*end\s+protocol\b", line, flags=re.IGNORECASE):
                in_protocol = False
                continue
            if in_protocol:
                # protocol contains actions; collect them for modelapi protocol block
                if not self._not_action(line) or line.strip():
                    cleaned = _compact_action(line, keep_comment=True)
                    if cleaned:
                        self.parsed_protocol_actions.append(cleaned)
                continue
            if self._not_action(line):
                stripped_lines.append(line)
            else:
                self.parsed_actions.append(_compact_action(line, keep_comment=True))

        # let's remove begin/end actions, rarely used but should be removed
        remove_from = -1
        remove_to = -1
        for iline, line in enumerate(stripped_lines):
            if re.match(r"\s*(begin)\s+(actions)\s*", line):
                remove_from = iline
            elif re.match(r"\s*(end)\s+(actions)\s*", line):
                remove_to = iline

        if remove_from >= 0:
            # we have a begin/end actions block
            if remove_to < 0:
                msg = f'There is a "begin actions" statement at line {remove_from} without a matching "end actions" statement'
                raise BNGFileError(model_path, message=msg)
            stripped_lines = (
                stripped_lines[:remove_from] + stripped_lines[remove_to + 1 :]
            )
        elif remove_to >= 0:
            msg = f'There is an "end actions" statement at line {remove_to} without a matching "begin actions" statement'
            raise BNGFileError(model_path, message=msg)

        # open new file and write just the model
        stripped_model = os.path.join(folder, model_file)
        if self.generate_network:
            stripped_lines += ["generate_network({overwrite=>1})"]
        stripped_lines = [x + "\n" for x in stripped_lines]
        with open(stripped_model, "w", encoding="UTF-8") as sf:
            sf.writelines(stripped_lines)
        return stripped_model

    def _not_action(self, line) -> bool:
        # Anchor the match to the start of the left-stripped line, matching the
        # pinned PyBioNetGen 28bf351 contract. A substring test misclassifies
        # definitions such as ``conversion(t) = ...`` (which contains
        # ``version(``) as actions and drops them from the stripped model.
        stripped = line.lstrip()
        for action in self._action_list:
            if stripped.startswith(action):
                return False
        return True

    def write_xml(self, open_file, xml_type="bngxml", bngl_str=None) -> bool:
        """
        Write BNG-XML or SBML for this file, or for an explicit BNGL string.

        When the compiled BNG3 backend is available, both inputs use the
        canonical parser and writers.  The Perl route remains available only
        as a compatibility fallback for environments that cannot import the
        compiled backend.
        """
        if bngl_str is None:
            try:
                bngl_str = _read_bngl_text(self.path)
            except OSError as exc:
                raise BNGFileError(
                    self.path, message=f"Could not read BNGL file: {exc}"
                ) from exc

        xml_type = str(xml_type).lower()

        # Keep the compatibility facade on the same canonical implementation
        # as the modern Model API whenever the extension is present.
        try:
            from bionetgen import _bionetgen_cpp as cpp
        except ImportError:
            cpp = None

        if cpp is not None:
            if xml_type not in {"bngxml", "sbml"}:
                print("XML type {} not recognized".format(xml_type))
                return False

            cpp_model = cpp.parse_string(bngl_str)
            if xml_type == "bngxml":
                content = cpp.io.write_xml_string(cpp_model)
            else:
                network = cpp.generate_network(cpp_model)
                with tempfile.TemporaryDirectory(prefix="pybng-") as temp_folder:
                    sbml_path = os.path.join(temp_folder, "model.xml")
                    cpp.io.write_sbml(cpp_model, network, sbml_path)
                    with open(sbml_path, "r", encoding="UTF-8") as sbml_file:
                        content = sbml_file.read()

            try:
                open_file.seek(0)
                open_file.truncate(0)
            except (AttributeError, OSError):
                pass
            open_file.write(content)
            open_file.seek(0)
            return True

        if self.bngexec is None:
            raise BNGFileError(
                self.path,
                message=(
                    "BNG3 compiled backend is unavailable and no BNG2.pl "
                    "compatibility executable was found"
                ),
            )

        cur_dir = os.getcwd()
        # temporary folder to work in
        temp_folder = tempfile.mkdtemp(prefix="pybng_")
        try:
            # write the current model to temp folder
            os.chdir(temp_folder)
            with open("temp.bngl", "w", encoding="UTF-8") as f:
                f.write(bngl_str)
            # run with --xml
            # TODO: Make output supression an option somewhere
            if xml_type == "bngxml":
                rc, _ = run_command(
                    ["perl", self.bngexec, "--xml", "temp.bngl"], suppress=self.suppress
                )
                if rc != 0:
                    print("XML generation failed")
                    return False
                else:
                    # we should now have the XML file
                    with open("temp.xml", "r", encoding="UTF-8") as f:
                        content = f.read()
                        open_file.write(content)
                    # go back to beginning
                    open_file.seek(0)
                    return True
            elif xml_type == "sbml":
                if self.bngexec is None:
                    print(
                        "SBML generation requires BNG2.pl (BioNetGen) to be installed."
                    )
                    return False
                command = ["perl", self.bngexec, "temp.bngl"]
                rc, _ = run_command(command, suppress=self.suppress)
                if rc != 0:
                    print("SBML generation failed")
                    return False
                else:
                    # we should now have the SBML file
                    with open("temp_sbml.xml", "r", encoding="UTF-8") as f:
                        content = f.read()
                        open_file.write(content)
                    open_file.seek(0)
                    return True
            else:
                print("XML type {} not recognized".format(xml_type))
                return False
        finally:
            os.chdir(cur_dir)
            try:
                shutil.rmtree(temp_folder)
            except Exception:
                pass
