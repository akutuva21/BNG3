import os
from tempfile import TemporaryFile

from bionetgen.core.exc import BNGParseError, BNGModelError
from .bngfile import BNGFile, _compact_action
from .xmlparsers import ParameterBlockXML, CompartmentBlockXML, ObservableBlockXML
from .xmlparsers import SpeciesBlockXML, MoleculeTypeBlockXML, FunctionBlockXML
from .xmlparsers import (
    RuleBlockXML,
    EnergyPatternBlockXML,
    BarrierPatternBlockXML,
    PopulationMapBlockXML,
)
from .blocks import ActionBlock, ProtocolBlock
from bionetgen.core.utils.utils import ActionList


def _default_bng_path():
    try:
        from bionetgen.core.defaults import BNGDefaults

        return BNGDefaults().bng_path
    except Exception:
        return None


def_bng_path = _default_bng_path()


class BNGParser:
    """
    Parser object that deals with reading in the BNGL file and
    setting up the model object

    Usage: BNGParser(bngl_path)
           BNGParser(bngl_path, BNGPATH)

    Attributes
    ----------
    bngfile : BNGFile
        BNGFile object that's responsible for .bngl file manipulations
    to_parse_actions : bool
        whether to parse the actions in a BNGL file or not
    alist : ActionList
        action list object that is used to deal with all things related to actions

    Methods
    -------
    parse_model(model_obj)
        parses the BNGL model at the given path and adds everything to a given model object
    parse_xml(xml_str)
        parses given xml string and adds everything to a given model object
    """

    def __init__(
        self,
        path,
        BNGPATH=def_bng_path,
        parse_actions=True,
        generate_network=False,
        suppress=True,
        verbose=False,
    ) -> None:
        self.to_parse_actions = parse_actions
        self.verbose = verbose
        self.bngfile = BNGFile(path, generate_network=generate_network, suppress=True)
        self.alist = ActionList()
        self._action_parser_ready = False

    def _ensure_action_parser(self) -> bool:
        if self._action_parser_ready:
            return True
        try:
            self.alist.define_parser()
        except ImportError:
            return False
        self._action_parser_ready = True
        return True

    def parse_model(self, model_obj) -> None:
        """
        Will determine the parser route eventually and call the right
        parser
        """
        self._parse_model_bngpl(model_obj)
        if self.to_parse_actions:
            self.parse_actions(model_obj)

    @staticmethod
    def _detect_model_file_kind(model_file: str) -> str:
        """Detect whether ``model_file`` is BNGL or BNG-XML without requiring a specific extension."""
        lower = model_file.lower()
        if lower.endswith(".bngl"):
            return "bngl"
        if lower.endswith(".xml"):
            return "xml"
        try:
            with open(model_file, "r", encoding="utf-8", errors="replace") as f:
                head = f.read(1024).lstrip()
        except OSError:
            return "bngl"
        if head.startswith("<"):
            return "xml"
        return "bngl"

    def _parse_model_bngpl(self, model_obj) -> None:
        """
        Uses BNG2.pl to generate the BNG-XML file and passes that
        to parse_xml method to fill up the model object appropriately
        """
        import os
        import tempfile

        # get file path
        model_input = self.bngfile.path

        # Support existing files of any extension by sniffing content when needed
        kind = (
            self._detect_model_file_kind(model_input)
            if isinstance(model_input, str)
            and (
                model_input.lower().endswith((".bngl", ".xml"))
                or os.path.isfile(model_input)
            )
            else None
        )

        # this route runs BNG2.pl on the bngl and parses
        # the XML instead
        if kind == "bngl":
            # TODO: Add verbosity option to the library
            # print("Attempting to generate XML")
            with TemporaryFile("w+") as xml_file:
                if self.bngfile.generate_xml(xml_file):
                    # TODO: Add verbosity option to the library
                    xmlstr = xml_file.read()
                    # < is not a valid XML character, we need to replace it
                    xmlstr = xmlstr.replace('relation="<', 'relation="&lt;')
                    self.parse_xml(xmlstr, model_obj)
                    model_obj.reset_compilation_tags()
                else:
                    raise BNGModelError(
                        self.bngfile.path, message="XML file couldn't be generated"
                    )
        elif kind == "xml":
            with open(model_input, "r") as f:
                xml_str = f.read()
            # < is not a valid XML character, we need to replace it
            xmlstr = xml_str.replace('relation="<', 'relation="&lt;')
            self.parse_xml(xmlstr, model_obj)
            model_obj.reset_compilation_tags()
        else:
            # Support inline BNGL/XML strings or content passed as a path-like string.
            if isinstance(model_input, str) and not os.path.exists(model_input):
                stripped = model_input.lstrip()
                if stripped.startswith("<"):
                    xmlstr = stripped.replace('relation="<', 'relation="&lt;')
                    self.parse_xml(xmlstr, model_obj)
                    model_obj.reset_compilation_tags()
                    return
                if "begin model" in model_input or "\n" in model_input:
                    with tempfile.NamedTemporaryFile(
                        "w+", suffix=".bngl", delete=False, encoding="utf-8"
                    ) as tmp:
                        tmp.write(model_input)
                        tmp_path = tmp.name
                    try:
                        original_path = self.bngfile.path
                        self.bngfile.path = tmp_path
                        with TemporaryFile("w+") as xml_file:
                            if self.bngfile.generate_xml(xml_file):
                                xmlstr = xml_file.read()
                                xmlstr = xmlstr.replace('relation="<', 'relation="&lt;')
                                self.parse_xml(xmlstr, model_obj)
                                model_obj.reset_compilation_tags()
                            else:
                                raise BNGModelError(
                                    original_path,
                                    message="XML file couldn't be generated",
                                )
                    finally:
                        self.bngfile.path = original_path
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
                    return
            raise NotImplementedError(
                "The extension of {} is not supported".format(model_input)
            )

    def _parse_action_strings(self, action_strings, block):
        if not self._ensure_action_parser():
            raise BNGParseError(
                self.bngfile.path,
                "pyparsing is required to parse actions in model API input",
            )
        for action in action_strings:
            action = _compact_action(action)
            # if we don't have anything left, move on
            if len(action) == 0:
                continue
            # use pyparsing for parsing the action into a list
            try:
                action_list = self.alist.action_parser.parseString(action)
            except Exception:
                raise BNGParseError(
                    self.bngfile.path, f"Failed to parse action {action}"
                )
            # we could have ";" in the action, so we need to remove it
            if len(action_list) > 0 and action_list[-1] == ";":
                _ = action_list.pop(-1)
            # first value is always the action type, remove
            atype = action_list.pop(0)
            # all actions have "()", remove
            action_list = action_list[1:-1]
            # be done if we don't have anything left
            if len(action_list) == 0:
                block.add_action(atype, {})
                if atype in self.alist.square_braces and block.items:
                    block.items[-1]._use_square_braces = False
                continue
            # argument parsing
            if atype in self.alist.no_setter_syntax:
                if len(action_list) == 1:
                    block.add_action(atype, {action_list[0]: None})
                    continue
                elif len(action_list) == 3 and action_list[1] == ",":
                    block.add_action(
                        atype, {action_list[0]: None, action_list[2]: None}
                    )
                    continue
            elif atype in self.alist.square_braces:
                has_brackets = len(action_list) > 0 and action_list[0] == "["
                if has_brackets:
                    action_list = action_list[1:-1]
                arg_dict = {}
                for arg in action_list:
                    if arg != ",":
                        arg_dict[arg] = None
                block.add_action(atype, arg_dict)
                if block.items:
                    block.items[-1]._use_square_braces = has_brackets
                continue
            elif atype in self.alist.normal_types:
                if len(action_list) > 0 and action_list[0] == "{":
                    action_list = action_list[1:-1]
                arg_dict = {}
                if len(action_list) == 0:
                    block.add_action(atype, arg_dict)
                    continue
                while len(action_list) > 0:
                    arg_name = action_list.pop(0)
                    connector = action_list.pop(0)
                    if connector != "=>":
                        raise BNGParseError(
                            self.bngfile.path, f"Action {action} is malformed"
                        )
                    if arg_name in self.alist.irregular_args:
                        arg_type = self.alist.irregular_args[arg_name]
                        if arg_type == "dict":
                            if action_list and action_list[0] == "{":
                                action_list.pop(0)
                                value_str = "{"
                                end_curly = None
                                while end_curly is None:
                                    dict_key = action_list.pop(0)
                                    if dict_key == "}":
                                        end_curly = dict_key
                                    else:
                                        if len(value_str) > 1:
                                            value_str += ","
                                        dict_conn = action_list.pop(0)
                                        dict_val = action_list.pop(0)
                                        if dict_conn != "=>":
                                            raise BNGParseError(
                                                self.bngfile.path,
                                                f"Action {action} is malformed",
                                            )
                                        value_str += dict_key + dict_conn + dict_val
                                value_str += "}"
                                arg_value = value_str
                            else:
                                arg_value = action_list.pop(0)
                        elif arg_type == "list":
                            start_curly = action_list.pop(0)
                            if start_curly != "[":
                                raise BNGParseError(
                                    self.bngfile.path,
                                    f"Action {action} is malformed",
                                )
                            value_str = "["
                            end_curly = None
                            while end_curly is None:
                                argument_element = action_list.pop(0)
                                if argument_element == "]":
                                    end_curly = argument_element
                                else:
                                    if len(value_str) > 1:
                                        value_str += ","
                                    value_str += argument_element
                            value_str += "]"
                            arg_value = value_str
                        else:
                            arg_value = action_list.pop(0)
                    else:
                        arg_value = action_list.pop(0)
                    arg_dict[arg_name] = arg_value
                block.add_action(atype, arg_dict)
                continue
            else:
                raise BNGParseError(
                    self.bngfile.path, f"Action type {atype} is not recognized."
                )

    def parse_actions(self, model_obj):
        """
        Uses ActionList object to parse actions and turn them into
        action objects and fill up the ActionsBlock with them.
        """
        parsed_protocol = getattr(self.bngfile, "parsed_protocol_actions", [])
        if len(parsed_protocol) > 0:
            pblock = ProtocolBlock()
            self._parse_action_strings(parsed_protocol, pblock)
            model_obj.add_block(pblock)
        if len(self.bngfile.parsed_actions) > 0:
            ablock = ActionBlock()
            self._parse_action_strings(self.bngfile.parsed_actions, ablock)
            model_obj.add_block(ablock)

    def parse_xml(self, xml_str, model_obj) -> None:
        """
        The main parsing method that parses the contents of a dictionary
        created from the BNG-XML file using `xmltodict` library. This method
        will use XML parser objects to generate each block to attach to the
        model object
        """
        try:
            import xmltodict

            xml_dict = xmltodict.parse(xml_str)
        except ImportError:
            xml_dict = self._parse_xml_stdlib(xml_str)
        # catch non-BNG XML files
        root_key = next(iter(xml_dict.keys())) if xml_dict else None
        if root_key not in ("sbml", "model") and not (
            isinstance(xml_dict.get(root_key), dict) and "model" in xml_dict[root_key]
        ):
            raise BNGParseError(
                self.bngfile.path,
                "Input model is invalid. Please ensure model is in proper BNGL or BNG-XML format",
            )
        if root_key == "model":
            xml_dict = {"sbml": {"model": xml_dict["model"]}}
        root_key = "sbml" if "sbml" in xml_dict else next(iter(xml_dict.keys()))
        if "model" not in xml_dict[root_key]:
            raise BNGParseError(
                self.bngfile.path,
                "Input model is invalid. Please ensure model is in proper BNGL or BNG-XML format",
            )
        model_obj.xml_dict = xml_dict
        first_key = list(xml_dict.keys())[0]
        xml_model = xml_dict[first_key]["model"]
        raw_id = str(xml_model.get("@id") or "model").strip()
        safe_id = os.path.basename(raw_id.replace("\\", "/").replace("\x00", ""))
        if not safe_id or safe_id in {".", ".."}:
            safe_id = "model"
        model_obj.model_name = safe_id
        for listkey in xml_model.keys():
            if listkey == "ListOfParameters":
                param_list = xml_model[listkey]
                if param_list is not None:
                    params = param_list["Parameter"]
                    xml_parser = ParameterBlockXML(params)
                    model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfObservables":
                obs_list = xml_model[listkey]
                if obs_list is not None:
                    obs = obs_list["Observable"]
                    xml_parser = ObservableBlockXML(obs)
                    model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfCompartments":
                comp_list = xml_model[listkey]
                if comp_list is not None:
                    comps = comp_list.get("Compartment", comp_list.get("compartment"))
                    if comps is not None:
                        xml_parser = CompartmentBlockXML(comps)
                        model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfMoleculeTypes":
                mtypes_list = xml_model[listkey]
                if mtypes_list is not None:
                    mtypes = mtypes_list["MoleculeType"]
                    xml_parser = MoleculeTypeBlockXML(mtypes)
                    model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfSpecies":
                species_list = xml_model[listkey]
                if species_list is not None:
                    species = species_list["Species"]
                    xml_parser = SpeciesBlockXML(species)
                    model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfReactionRules":
                rrules_list = xml_model[listkey]
                if rrules_list is not None:
                    rrules = rrules_list["ReactionRule"]
                    xml_parser = RuleBlockXML(rrules)
                    model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfFunctions":
                # TODO: Optional expression parsing?
                # TODO: Add arguments correctly
                func_list = xml_model[listkey]
                if func_list is not None:
                    funcs = func_list["Function"]
                    xml_parser = FunctionBlockXML(funcs)
                    model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfEnergyPatterns":
                ep_list = xml_model[listkey]
                if ep_list is not None:
                    eps = ep_list["EnergyPattern"]
                    xml_parser = EnergyPatternBlockXML(eps)
                    model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfBarrierPatterns":
                bp_list = xml_model[listkey]
                if bp_list is not None and "BarrierPattern" in bp_list:
                    bps = bp_list["BarrierPattern"]
                    xml_parser = BarrierPatternBlockXML(bps)
                    model_obj.add_block(xml_parser.parsed_obj)
            elif listkey == "ListOfPopulationMaps":
                pm_list = xml_model[listkey]
                if pm_list is not None:
                    pms = pm_list["PopulationMap"]
                    xml_parser = PopulationMapBlockXML(pms)
                    model_obj.add_block(xml_parser.parsed_obj)
        # And that's the end of parsing
        # TODO: Add verbosity option to the library
        # print("Parsing complete")

    @staticmethod
    def _parse_xml_stdlib(xml_str):
        import xml.etree.ElementTree as ET

        def local_name(tag):
            if "}" in tag:
                return tag.rsplit("}", 1)[1]
            return tag

        def convert(node):
            children = list(node)
            value = {}
            for key, attr_value in node.attrib.items():
                attr_name = local_name(key)
                value[f"@{attr_name}"] = attr_value

            if children:
                grouped = {}
                for child in children:
                    child_name = local_name(child.tag)
                    child_value = convert(child)
                    if child_name in grouped:
                        existing = grouped[child_name]
                        if not isinstance(existing, list):
                            grouped[child_name] = [existing]
                        grouped[child_name].append(child_value)
                    else:
                        grouped[child_name] = child_value
                value.update(grouped)

            text = (node.text or "").strip()
            if not children and text:
                if value:
                    value["#text"] = text
                else:
                    return text
            elif children and text:
                value["#text"] = text
            return value if value else (text if text else None)

        root = ET.fromstring(xml_str)
        return {local_name(root.tag): convert(root)}
