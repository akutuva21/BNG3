"""Compatibility contracts for the legacy ``BNGFile`` facade."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET

from bionetgen.modelapi.bngfile import BNGFile


def test_write_xml_accepts_the_file_owned_bngl_source(tmp_path):
    source = tmp_path / "file_owned.bngl"
    source.write_text("""
begin model
begin parameters
    k 1
end parameters
begin molecule types
    A()
end molecule types
begin seed species
    A() 2
end seed species
begin reaction rules
    A() -> 0 k
end reaction rules
end model
""")

    output = io.StringIO()
    assert BNGFile(str(source)).write_xml(output)

    root = ET.fromstring(output.getvalue())
    assert root.tag.endswith("sbml")
    assert root.find(".//{*}ListOfReactionRules") is not None


def test_write_xml_file_owned_source_supports_sbml(tmp_path):
    source = tmp_path / "file_owned_sbml.bngl"
    source.write_text("""
begin model
begin parameters
    k 1
end parameters
begin molecule types
    A()
end molecule types
begin seed species
    A() 2
end seed species
begin observables
    Molecules Atot A()
end observables
begin reaction rules
    A() -> 0 k
end reaction rules
end model
""")

    output = io.StringIO()
    assert BNGFile(str(source)).write_xml(output, xml_type="sbml")

    root = ET.fromstring(output.getvalue())
    assert root.tag.endswith("sbml")
    assert root.find(".//{*}listOfReactions") is not None


def test_legacy_bngmodel_loads_blocks_without_perl_bng(tmp_path):
    import bionetgen

    source = tmp_path / "legacy_modelapi.bngl"
    source.write_text("""
begin model
begin parameters
    k 1
end parameters
begin molecule types
    A()
end molecule types
begin seed species
    A() 2
end seed species
begin reaction rules
    A() -> 0 k
end reaction rules
end model
""")

    model = bionetgen.bngmodel(str(source))

    assert model.model_name == "legacy_modelapi"
    assert len(model.parameters) == 1
    assert len(model.molecule_types) == 1
    assert len(model.species) == 1
    assert len(model.rules) == 1


def test_issue14_strip_actions_normalizes_crlf_line_continuations(tmp_path):
    """CRLF line endings must normalize like universal newlines before joining continuations."""
    from bionetgen.modelapi.bngfile import BNGFile

    model_text = (
        "begin functions\n"
        "   # commented-out definition whose continuation marker is inside a comment\n"
        "   # foo()=if(t<42,0,\\\n"
        "   foo()=if(t<42,9.899,\\\n"
        "          1/(1+t))\n"
        "end functions\n"
    )
    model_path = tmp_path / "comment_cont_crlf.bngl"
    model_path.write_bytes(model_text.replace("\n", "\r\n").encode("utf-8"))
    folder = tmp_path / "stripped"
    folder.mkdir()
    bng_file = BNGFile(str(model_path))
    stripped_path = bng_file.strip_actions(str(model_path), str(folder))
    with open(stripped_path, encoding="utf-8") as fh:
        stripped = fh.read()

    assert "   # foo()=if(t<42,0,\\\n" in stripped
    assert "   foo()=if(t<42,9.899,          1/(1+t))\n" in stripped
    assert "\r" not in stripped
    assert bng_file.parsed_actions == []
