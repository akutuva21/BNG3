import json
import re


class BNGNotebook:
    """
    This is a class for writing BNG notebook from a template
    and given arguments.

    Initalize with keywords to replace values in the template.
    E.g. BNGNotebook(template_file, TEST="CHANGE").write(outfile)
    will write the template file to outfile while changing every
    instance of "TEST" to "CHANGE"

    Attributes
    ----------
    template : str
        the notebook template to use
    odict : dict
        the dictionary built from keywords the class is initalized with

    Methods
    -------
    write(outfile)
        writes the template file to outfile, replacing keywords
    """

    def __init__(self, nb_template, **kwargs):
        self.template = nb_template
        self.odict = {}
        for key, value in kwargs.items():
            self.odict[key] = value

    @staticmethod
    def _replace_in_source_line(line: str, odict: dict, *, is_code: bool) -> str:
        if not odict:
            return line
        if not is_code:
            pattern = re.compile(
                "|".join(re.escape(key) for key in sorted(odict, key=len, reverse=True))
            )
            return pattern.sub(lambda m: str(odict[m.group(0)]), line)
        tokens: list[str] = []
        replacements: dict[str, str] = {}
        for key in sorted(odict, key=len, reverse=True):
            escaped_literal = json.dumps(str(odict[key]))
            inner_escaped = escaped_literal[1:-1]
            for quoted in (f'"{key}"', f"'{key}'"):
                tokens.append(re.escape(quoted))
                replacements[quoted] = escaped_literal
            tokens.append(re.escape(key))
            replacements[key] = inner_escaped
        pattern = re.compile("|".join(tokens))
        return pattern.sub(lambda m: replacements[m.group(0)], line)

    def write(self, outfile):
        """
        This method will overwrite the given arguments
        """
        with open(self.template, "r", encoding="utf-8") as f:
            raw_content = f.read()

        try:
            notebook_data = json.loads(raw_content)
        except json.JSONDecodeError:
            updated = raw_content
            for key, raw_value in self.odict.items():
                updated = updated.replace(key, str(raw_value))
            with open(outfile, "w", encoding="utf-8") as f:
                f.write(updated)
            return

        if isinstance(notebook_data, dict) and isinstance(
            notebook_data.get("cells"), list
        ):
            for cell in notebook_data["cells"]:
                if not isinstance(cell, dict) or "source" not in cell:
                    continue
                is_code = cell.get("cell_type") == "code"
                source = cell["source"]
                if isinstance(source, list):
                    cell["source"] = [
                        self._replace_in_source_line(
                            str(line), self.odict, is_code=is_code
                        )
                        for line in source
                    ]
                elif isinstance(source, str):
                    cell["source"] = self._replace_in_source_line(
                        source, self.odict, is_code=is_code
                    )

        with open(outfile, "w", encoding="utf-8") as f:
            json.dump(notebook_data, f, indent=1)
            f.write("\n")
