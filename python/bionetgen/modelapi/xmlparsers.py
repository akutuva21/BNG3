import re

from .blocks import ParameterBlock, CompartmentBlock, ObservableBlock
from .blocks import SpeciesBlock, MoleculeTypeBlock
from .blocks import FunctionBlock, RuleBlock
from .blocks import EnergyPatternBlock, BarrierPatternBlock, PopulationMapBlock

from .pattern import Pattern, Molecule, Component

from .rulemod import RuleMod


###### Base object  ######
class XMLObj:
    """
    Base object that contains XMLs that is the parent of
    all XML object that will be used for BNGL blocks as
    we read from BNGXML. This sets up the python internals
    such as __repr__ and __str__ for the rest of the XML
    classes.

    This base class assumes at least two methods will be
    defined by each class that inherits this base object
    which are defined in the methods below.

    Attributes
    ----------
    xml : list/OrderedDict
        XML loaded via xmltodict to be parsed. Either a
        list of items or an OrderedDict.
    parsed_obj : obj
        appropriate parsed object, one of the Block objects

    Methods
    -------
    resolve_xml(xml)
        the method that parses the XML given and is written
        separately for each subclass of this one
    gen_string()
        the method to generate the string from the parsed
        object
    """

    def __init__(self, xml):
        self.xml = xml
        self.parsed_obj = self.parse_xml(self.xml)

    def __repr__(self):
        return self.gen_string()

    def __str__(self):
        return self.gen_string()

    def gen_string(self):
        return str(self.parsed_obj)

    def parse_xml(self, xml):
        """ """
        raise NotImplementedError

    def resolve_ratelaw(self, xml):
        """Resolve a rate-law node exactly as pinned PyBioNetGen does.

        Subclasses may override this for context-specific handling; the base
        implementation preserves the public ``XMLObj.resolve_ratelaw`` entry
        point and its fallback behaviour.
        """
        rate_type = xml.get("@type")
        if rate_type == "Ele":
            return xml["ListOfRateConstants"]["RateConstant"]["@value"]
        if rate_type == "Function":
            return xml["@name"]
        if rate_type in {"MM", "Sat", "Hill", "Arrhenius"}:
            args = xml["ListOfRateConstants"]["RateConstant"]
            if isinstance(args, list):
                arg_values = ",".join(arg["@value"] for arg in args)
            else:
                arg_values = args["@value"]
            return f"{rate_type}({arg_values})"
        print("don't recognize rate law type")
        return ""


###### Fundamental parsing objects ######
# This is for handling bond XMLs
class BondsXML:
    """
    Bonds XML parser, derived from XMLObj.
    """

    def __init__(self, bonds_xml=None):
        self.bonds_dict = {}
        if bonds_xml is not None:
            self.resolve_xml(bonds_xml)

    def set_xml(self, bonds_xml):
        self.resolve_xml(bonds_xml)

    def get_bond_id(self, comp):
        # Get the ID of the bond from an XML id something
        # belongs to, e.g. O1_P1_M1_C2
        num_bonds = comp["@numberOfBonds"]
        comp_id = comp["@id"]
        try:
            num_bonds = int(num_bonds)
        except (TypeError, ValueError):
            # This means we have something like +/?
            return num_bonds
        # use the comp_id to find the bond index from
        # self.bonds_dict
        comp_key = self.get_tpl_from_id(comp_id)
        bond_id = self.bonds_dict[comp_key]
        return bond_id

    def get_tpl_from_id(self, id_str):
        # ID str is looking like O1_P1_M2_C3
        # we are going to assume a 4-tuple per key
        id_list = id_str.split("_")
        id_tpl = tuple(id_list)
        return id_tpl

    def tpls_from_bond(self, bond):
        s1 = bond["@site1"]
        s2 = bond["@site2"]
        id_list_1 = s1.split("_")
        s1_tpl = tuple(id_list_1)
        id_list_2 = s2.split("_")
        s2_tpl = tuple(id_list_2)
        return (s1_tpl, s2_tpl)

    def resolve_xml(self, bonds_xml):
        # self.bonds_dict is a dictionary you can key
        # with the tuple taken from the ID and then
        # get a bond ID cleanly
        if isinstance(bonds_xml, list):
            for ibond, bond in enumerate(bonds_xml):
                bond_partner_1, bond_partner_2 = self.tpls_from_bond(bond)
                if bond_partner_1 not in self.bonds_dict:
                    self.bonds_dict[bond_partner_1] = [ibond + 1]
                else:
                    self.bonds_dict[bond_partner_1].append(ibond + 1)
                if bond_partner_2 not in self.bonds_dict:
                    self.bonds_dict[bond_partner_2] = [ibond + 1]
                else:
                    self.bonds_dict[bond_partner_2].append(ibond + 1)
        else:
            bond_partner_1, bond_partner_2 = self.tpls_from_bond(bonds_xml)
            self.bonds_dict[bond_partner_1] = [1]
            self.bonds_dict[bond_partner_2] = [1]


# The full pattern parser
class PatternXML(XMLObj):
    """
    Pattern XML parser, derived from XMLObj.

    Methods
    -------
    _process_mol(xml)
        processes a molecule XML dictionary and returns
        a Molecule object
    _process_comp(self, xml)
        processes a component XML dictionary and returns
        a list of Compartment objects
    """

    def __init__(self, xml) -> None:
        super().__init__(xml)

    def parse_xml(self, xml) -> Pattern:
        # initialize
        pattern = Pattern()
        if "ListOfBonds" in xml and xml["ListOfBonds"] is not None:
            bonds = BondsXML(xml["ListOfBonds"]["Bond"])
            pattern._bonds = bonds
            self._bonds = bonds
        else:
            bonds = BondsXML()
            pattern._bonds = bonds
            self._bonds = bonds
        # check for compartment and add if exists
        if "@compartment" in xml:
            pattern.compartment = xml["@compartment"]
        # check for label and add if exists
        if "@label" in xml:
            pattern.label = xml["@label"]
        # check to see if pattern is fixed
        if "@Fixed" in xml:
            if xml["@Fixed"] == "1":
                pattern.fixed = True
        # check to see if pattern is only matched once
        if "@matchOnce" in xml:
            if xml["@matchOnce"] == "1":
                pattern.MatchOnce = True
        # check for relation & quantity, add if exist
        if ("@relation" in xml) and ("@quantity" in xml):
            relation = xml["@relation"]
            quantity = xml["@quantity"]
            pattern.relation = relation
            try:
                n = int(quantity)
                f = float(quantity)
                if n == f:
                    pattern.quantity = quantity
            except ValueError:
                print("Quantity needs to be an integer")
        # check for either list of molecules or single molecule, add if exist
        mols = xml["ListOfMolecules"]["Molecule"]
        molecules = []
        if isinstance(mols, list):
            # list of molecules
            for mol in mols:
                mol_obj = self._process_mol(mol)
                molecules.append(mol_obj)
        else:
            # a single molecule
            mol_obj = self._process_mol(mols)
            molecules.append(mol_obj)
        pattern.molecules = molecules
        # return a complete pattern object
        return pattern

    def _process_mol(self, xml) -> Molecule:
        """ """
        # initialize
        molecule = Molecule()
        #
        if "@name" in xml:
            molecule.name = xml["@name"]
        #
        if "@label" in xml:
            molecule.label = xml["@label"]
        #
        if "@compartment" in xml:
            molecule.compartment = xml["@compartment"]
        #
        if "ListOfComponents" in xml:
            # Single molecule can't have bonds
            molecule.components = self._process_comp(
                xml["ListOfComponents"]["Component"]
            )
        #
        return molecule

    def _process_comp(self, xml) -> list:
        # bonds = compartment id, bond id
        # comp xml can be a list or a dict
        comp_list = []
        if isinstance(xml, list):
            # we have multiple and this is a list
            for comp in xml:
                component = Component()
                component.name = comp["@name"]
                if "@label" in comp:
                    component.label = comp["@label"]
                if "@state" in comp:
                    component.state = comp["@state"]
                if comp["@numberOfBonds"] != "0":
                    # DEBUG
                    bond_id = self._bonds.get_bond_id(comp)
                    for bi in bond_id:
                        component.bonds.append(bi)
                comp_list.append(component)
        else:
            # single comp, this is a dict
            component = Component()
            component.name = xml["@name"]
            if "@label" in xml:
                component.label = xml["@label"]
            if "@state" in xml:
                component.state = xml["@state"]
            if xml["@numberOfBonds"] != "0":
                bond_id = self._bonds.get_bond_id(xml)
                for bi in bond_id:
                    component.bonds.append(bi)
            comp_list.append(component)
        return comp_list


# Helper parser for pattern list (for observables)
class PatternListXML:
    """
    Pattern list XML parser. Takes a list of patterns
    and parses them using PatternXML and generates a
    list of patterns.

    Attributes
    ----------
    patterns : list[Pattern]
        list of patterns parsed from the XML dict list
    """

    def __init__(self, xml) -> None:
        self.patterns = self.parse_xml(xml)

    def parse_xml(self, xml) -> list:
        pats = xml["Pattern"]
        patterns = []
        if isinstance(pats, list):
            # we have multiple patterns so this is a list
            for pattern in pats:
                patterns.append(PatternXML(pattern).parsed_obj)
        else:
            patterns.append(PatternXML(pats).parsed_obj)
        return patterns


###### Parsers ######
class ParameterBlockXML(XMLObj):
    """
    PatternBlock XML parser, derived from XMLObj. Creates
    a ParameterBlock that contains the parameters parsed.
    """

    def __init__(self, xml) -> None:
        super().__init__(xml)

    def parse_xml(self, xml) -> ParameterBlock:
        # make block
        block = ParameterBlock()
        # parse parameters
        if isinstance(xml, list):
            for b in xml:
                # add content to line
                name = b["@id"]
                value = b["@value"]
                # If "@expr" is set, it supercedes value
                if "@expr" in b:
                    value = b["@expr"]
                block.add_parameter(name, value)
        else:
            # add content to line
            name = xml["@id"]
            value = xml["@value"]
            if "@expr" in xml:
                value = xml["@expr"]
            # add to list of lines
            block.add_parameter(name, value)
        block.reset_compilation_tags()
        return block


#
class CompartmentBlockXML(XMLObj):
    """
    CompartmentBlock XML parser, derived from XMLObj. Creates
    a CompartmentBlock that contains the compartments parsed.
    """

    def __init__(self, xml) -> None:
        super().__init__(xml)

    def parse_xml(self, xml):
        block = CompartmentBlock()

        if isinstance(xml, list):
            for comp in xml:
                cname = comp["@id"]
                dim = comp["@spatialDimensions"]
                raw_size = (
                    comp.get("@sizeParameter")
                    or comp.get("@sizeExpression")
                    or comp["@size"]
                )
                size = re.sub(r"\s+", "", str(raw_size))
                outside = None
                if "@outside" in comp:
                    outside = comp["@outside"]
                block.add_compartment(cname, dim, size, outside=outside)
        else:
            cname = xml["@id"]
            dim = xml["@spatialDimensions"]
            raw_size = (
                xml.get("@sizeParameter") or xml.get("@sizeExpression") or xml["@size"]
            )
            size = re.sub(r"\s+", "", str(raw_size))
            outside = None
            if "@outside" in xml:
                outside = xml["@outside"]
            block.add_compartment(cname, dim, size, outside=outside)

        block.reset_compilation_tags()
        return block


#
class ObservableBlockXML(XMLObj):
    """
    ObservableBlock XML parser, derived from XMLObj. Creates
    an ObservableBlock that contains the observables parsed.
    """

    def __init__(self, xml) -> None:
        super().__init__(xml)

    def parse_xml(self, xml) -> ObservableBlock:
        #
        block = ObservableBlock()
        #
        if isinstance(xml, list):
            for b in xml:
                name = b["@name"]
                otype = b["@type"]
                patterns = PatternListXML(b["ListOfPatterns"]).patterns
                block.add_observable(name, otype, patterns)
        else:
            name = xml["@name"]
            otype = xml["@type"]
            patterns = PatternListXML(xml["ListOfPatterns"]).patterns
            block.add_observable(name, otype, patterns)
        #
        return block


#
class SpeciesBlockXML(XMLObj):
    """
    SpeciesBlock XML parser, derived from XMLObj. Creates
    a SpeciesBlock that contains the species parsed.
    """

    def __init__(self, xml):
        super().__init__(xml)

    def parse_xml(self, xml):
        block = SpeciesBlock()

        if isinstance(xml, list):
            # we have multiple patterns so this is a list
            for spec in xml:
                pattern = PatternXML(spec)
                count = spec["@concentration"]
                block.add_species(pattern, count)
        else:
            pattern = PatternXML(xml)
            count = xml["@concentration"]
            block.add_species(pattern, count)

        return block


#
class MoleculeTypeBlockXML(XMLObj):
    """
    MoleculeTypeBlock XML parser, derived from XMLObj. Creates
    a MoleculeTypeBlock that contains the molecule types parsed.

    Methods
    -------
    add_molecule_type_to_block(block,xml)
        parses the XML to create a MoleculeType object and
        adds it to a given MoleculeTypeBlock object
    """

    def __init__(self, xml):
        super().__init__(xml)

    def parse_xml(self, xml):
        block = MoleculeTypeBlock()
        #
        if isinstance(xml, list):
            for md in xml:
                self.add_molecule_type_to_block(block, md)
        else:
            self.add_molecule_type_to_block(block, xml)
        #
        return block

    def add_molecule_type_to_block(self, block, xml):
        name = xml["@id"]
        components = []
        if "ListOfComponentTypes" in xml and xml["ListOfComponentTypes"] is not None:
            comp_obj = Component()
            comp_dict = xml["ListOfComponentTypes"]["ComponentType"]
            if "@id" in comp_dict:
                comp_obj.name = comp_dict["@id"]
                if "ListOfAllowedStates" in comp_dict:
                    # we have states
                    al_states = comp_dict["ListOfAllowedStates"]["AllowedState"]
                    if isinstance(al_states, list):
                        for state in al_states:
                            comp_obj.states.append(state["@id"])
                    else:
                        comp_obj.states.append(al_states["@id"])
                components.append(comp_obj)
            else:
                # multiple components
                for comp in comp_dict:
                    comp_obj = Component()
                    comp_obj.name = comp["@id"]
                    if "ListOfAllowedStates" in comp:
                        # we have states
                        al_states = comp["ListOfAllowedStates"]["AllowedState"]
                        if isinstance(al_states, list):
                            for state in al_states:
                                comp_obj.states.append(state["@id"])
                        else:
                            comp_obj.states.append(al_states["@id"])
                    components.append(comp_obj)
        population = str(xml.get("@population", "0")) == "1"
        block.add_molecule_type(name, components)
        if population:
            block.items[name].population = True


class FunctionBlockXML(XMLObj):
    # TODO for some reason the resolve_xml doesn't set the full
    # function string and it's also not used downstream.

    """
    FunctionBlock XML parser, derived from XMLObj. Creates
    a FunctionBlock that contains the functions parsed.

    Methods
    -------
    get_arguments(xml)
        parses the argument list XML and returns a list of
        argument names
    """

    def __init__(self, xml):
        super().__init__(xml)

    @staticmethod
    def _resolve_tfun_expr(f_xml, expr: str) -> str:
        if (
            not isinstance(expr, str)
            or "__TFUN_VAL__" not in expr
            or f_xml.get("@type") != "TFUN"
        ):
            return expr
        counter = f_xml.get("@ctrName") or "time"
        if f_xml.get("@mode") == "file" and f_xml.get("@file"):
            pieces = [f'"{f_xml["@file"]}"', counter]
        else:
            xs = f_xml.get("@xData", "")
            ys = f_xml.get("@yData", "")
            pieces = [f"[{xs}]", f"[{ys}]", counter]
        method = f_xml.get("@method")
        if method and method != "linear":
            pieces.append(f'method=>"{method}"')
        return expr.replace("__TFUN_VAL__", f"tfun({','.join(pieces)})")

    def parse_xml(self, xml):
        block = FunctionBlock()
        #
        entries = xml if isinstance(xml, list) else [xml]
        for f in entries:
            fname = f["@id"]
            expr = self._resolve_tfun_expr(f, f["Expression"])
            args = []
            if "ListOfArguments" in f and f["ListOfArguments"] is not None:
                args = self.get_arguments(f["ListOfArguments"]["Argument"])
            block.add_function(fname, expr, args=args)

        return block

    def get_arguments(self, xml) -> list:
        args = []
        if isinstance(xml, list):
            for arg in xml:
                args.append(arg["@id"])
            return args
        else:
            return [xml["@id"]]


class RuleBlockXML(XMLObj):
    """
    RuleBlock XML parser, derived from XMLObj. Creates
    a RuleBlock that contains the rules parsed.

    Methods
    -------
    resolve_ratelaw(xml)
        parses a rate law XML and returns the rate constant
    resolve_rxn_side(xml)
        parses either reactants or products XML and returns
        a list of Pattern objects
    get_operations(xml)
        creates and populates a list of operations and their arguments
    get_rule_mod(xml)
        stores rule modifier used by a given rule as a string
    """

    def __init__(self, xml):
        self.bidirectional = False
        super().__init__(xml)

    def parse_xml(self, xml):
        block = RuleBlock()

        # check for multiple rules and parse each one
        if isinstance(xml, list):
            for rule in xml:
                name = rule["@name"]
                reactants = self.resolve_rxn_side(rule["ListOfReactantPatterns"])
                products = self.resolve_rxn_side(rule["ListOfProductPatterns"])
                if "RateLaw" not in rule:
                    print(
                        "Rule seems to be missing a rate law, please make sure that XML exporter of BNGL supports whatever you are doing!"
                    )
                rate_constants = [self.resolve_ratelaw(rule["RateLaw"])]
                rule_modifier = self.get_rule_mod(rule)
                operations = []
                if rule.get("ListOfOperations") is not None:
                    if len(rule["ListOfOperations"]) > 0:
                        operations = self.get_operations(rule["ListOfOperations"])
                bidirectional = str(rule.get("@energyIncludeReverse", "0")) == "1"

                block.add_rule(
                    name,
                    reactants=reactants,
                    products=products,
                    rate_constants=rate_constants,
                    rule_mod=rule_modifier,
                    operations=operations,
                )
                if bidirectional:
                    block.items[name].bidirectional = True
        else:
            name = xml["@name"]
            reactants = self.resolve_rxn_side(xml["ListOfReactantPatterns"])
            products = self.resolve_rxn_side(xml["ListOfProductPatterns"])
            if "RateLaw" not in xml:
                print(
                    "Rule seems to be missing a rate law, please make sure that XML exporter of BNGL supports whatever you are doing!"
                )
            rate_constants = [self.resolve_ratelaw(xml["RateLaw"])]
            rule_modifier = self.get_rule_mod(xml)
            operations = (
                self.get_operations(xml["ListOfOperations"])
                if xml.get("ListOfOperations") is not None
                else []
            )
            bidirectional = str(xml.get("@energyIncludeReverse", "0")) == "1"

            block.add_rule(
                name,
                reactants=reactants,
                products=products,
                rate_constants=rate_constants,
                rule_mod=rule_modifier,
                operations=operations,
            )
            if bidirectional:
                block.items[name].bidirectional = True
        block.consolidate_rules()
        return block

    def resolve_ratelaw(self, xml):
        rate_type = xml["@type"]
        if rate_type == "Ele":
            rate_cts_xml = xml["ListOfRateConstants"]
            rate_cts = rate_cts_xml["RateConstant"]["@value"]
        elif rate_type == "Function":
            rate_cts = xml["@name"]
            list_args = xml.get("ListOfArguments")
            if isinstance(list_args, dict) and list_args.get("Argument") is not None:
                raw_args = list_args["Argument"]
                if isinstance(raw_args, list):
                    arg_ids = [arg["@id"] for arg in raw_args if "@id" in arg]
                elif isinstance(raw_args, dict) and "@id" in raw_args:
                    arg_ids = [raw_args["@id"]]
                else:
                    arg_ids = []
                if arg_ids:
                    rate_cts = f"{rate_cts}({','.join(arg_ids)})"
        elif (
            rate_type == "MM"
            or rate_type == "Sat"
            or rate_type == "Hill"
            or rate_type == "Arrhenius"
        ):
            # A function type
            rate_cts = rate_type + "("
            args = xml["ListOfRateConstants"]["RateConstant"]
            if isinstance(args, list):
                for iarg, arg in enumerate(args):
                    if iarg > 0:
                        rate_cts += ","
                    rate_cts += arg["@value"]
            else:
                rate_cts += args["@value"]
            rate_cts += ")"
        else:
            print("don't recognize rate law type")
        return rate_cts

    def resolve_rxn_side(self, xml):
        # this is either reactant or product
        if xml is None:
            return [Molecule()]
        elif "ReactantPattern" in xml:
            # this is a lhs/reactant side
            sl = []
            side = xml["ReactantPattern"]
            if "@compartment" in side:
                self.react_comp = side["@compartment"]
            else:
                self.react_comp = None
            if isinstance(side, list):
                # this is a list of reactant patterns
                for react in side:
                    sl.append(PatternXML(react).parsed_obj)
            else:
                sl.append(PatternXML(side).parsed_obj)
            return sl
        elif "ProductPattern" in xml:
            # rhs/product side
            side = xml["ProductPattern"]
            sl = []
            if "@compartment" in side:
                self.prod_comp = side["@compartment"]
            else:
                self.prod_comp = None
            if isinstance(side, list):
                # this is a list of product patterns
                for prod in side:
                    sl.append(PatternXML(prod).parsed_obj)
            else:
                sl.append(PatternXML(side).parsed_obj)
            return sl
        else:
            print("Can't parse rule XML {}".format(xml))
            return None

    def get_operations(self, xml):
        # TODO: create working operations class
        ops = []
        # List all possible operations & arguments
        ops_types = [
            "AddBond",
            "DeleteBond",
            "ChangeCompartment",
            "StateChange",
            "Add",
            "Delete",
        ]
        op_args = [
            "@site1",
            "@site2",
            "@id",
            "@source",
            "@destination",
            "@flipOrientation",
            "@moveConnected",
            "@site",
            "@finalState",
            "@DeleteMolecules",
        ]
        # Loop through valid arguments and record
        for op_type in ops_types:
            if op_type in xml:
                for op_arg in op_args:
                    if op_arg in xml:
                        n_op = xml[op_arg]
                        ops.append(n_op)
        return ops

    def get_rule_mod(self, xml):
        # TODO: create working rule mods class
        rule_mod = RuleMod()
        list_ops = xml.get("ListOfOperations") or {}
        # determine which rule mod is being used, if any
        if "Delete" in list_ops:
            del_op = list_ops["Delete"]
            if not isinstance(del_op, list):
                del_op = [del_op]  # Make sure del_op is list
            dmvals = [op.get("@DeleteMolecules", "0") for op in del_op]
            # All Delete operations in rule must have DeleteMolecules attribute or
            # it does not apply to the whole rule
            if all(val == "1" for val in dmvals):
                rule_mod.type = "DeleteMolecules"
                rule_mod.add_modifier(rule_mod.type)
                # JRF: I don't believe the id of the specific op rule_mod is currently used
                # rule_mod.id = op["@id"]
        if "ChangeCompartment" in list_ops:
            move_op = list_ops["ChangeCompartment"]
            if not isinstance(move_op, list):
                # get mod information & add to string
                mod_call = move_op.get("@moveConnected", "0")
                # check if modifier was called or automatic
                if mod_call == "1":
                    rule_mod.type = "MoveConnected"
                    rule_mod.id = move_op.get("@id")
                    rule_mod.source = move_op.get("@source")
                    rule_mod.destination = move_op.get("@destination")
                    rule_mod.flip = move_op.get("@flipOrientation")
                    rule_mod.call = mod_call
                    rule_mod.add_modifier("MoveConnected")
            else:
                rule_mod.id = []
                rule_mod.source = []
                rule_mod.destination = []
                rule_mod.flip = []
                rule_mod.call = []
                has_move_connected = False
                for mo in move_op:
                    if mo.get("@moveConnected", "0") == "1":
                        has_move_connected = True
                        rule_mod.type = "MoveConnected"
                        rule_mod.id.append(mo.get("@id"))
                        rule_mod.source.append(mo.get("@source"))
                        rule_mod.destination.append(mo.get("@destination"))
                        rule_mod.flip.append(mo.get("@flipOrientation"))
                        rule_mod.call.append(mo.get("@moveConnected"))
                if has_move_connected:
                    rule_mod.add_modifier("MoveConnected")

        if "RateLaw" in xml and isinstance(xml["RateLaw"], dict):
            ratelaw = xml["RateLaw"]
            if str(ratelaw.get("@totalrate", "0")) == "1":
                if rule_mod.type is None:
                    rule_mod.type = "TotalRate"
                    rule_mod.id = ratelaw.get("@id")
                    rule_mod.rate_type = ratelaw.get("@type")
                    rule_mod.name = ratelaw.get("@name")
                    rule_mod.call = ratelaw.get("@totalrate", "0")
                rule_mod.add_modifier("TotalRate")
            driving_work = ratelaw.get("@drivingWork")
            if driving_work:
                rule_mod.add_modifier(f"driven_by({driving_work})")

        def _pattern_id_map(side_xml, elem_key):
            id_map = {}
            if not isinstance(side_xml, dict) or elem_key not in side_xml:
                return id_map
            items = side_xml[elem_key]
            if not isinstance(items, list):
                items = [items]
            for idx, item in enumerate(items, start=1):
                if isinstance(item, dict) and "@id" in item:
                    id_map[item["@id"]] = idx
            return id_map

        rp_ids = _pattern_id_map(xml.get("ListOfReactantPatterns"), "ReactantPattern")
        pp_ids = _pattern_id_map(xml.get("ListOfProductPatterns"), "ProductPattern")
        for xml_tag, bngl_kw, id_map in (
            ("ListOfIncludeReactants", "include_reactants", rp_ids),
            ("ListOfExcludeReactants", "exclude_reactants", rp_ids),
            ("ListOfIncludeProducts", "include_products", pp_ids),
            ("ListOfExcludeProducts", "exclude_products", pp_ids),
        ):
            filter_xml = xml.get(xml_tag)
            if filter_xml is None:
                continue
            entries = filter_xml if isinstance(filter_xml, list) else [filter_xml]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                target_id = entry.get("@id", "")
                pat_idx = id_map.get(target_id)
                if pat_idx is None:
                    digits = ""
                    for ch in reversed(str(target_id)):
                        if ch.isdigit():
                            digits = ch + digits
                        else:
                            break
                    pat_idx = int(digits) if digits else 1
                raw_pats = entry.get("Pattern")
                if raw_pats is None:
                    continue
                pat_list = raw_pats if isinstance(raw_pats, list) else [raw_pats]
                pat_strs = [str(PatternXML(p).parsed_obj) for p in pat_list]
                if pat_strs:
                    rule_mod.add_modifier(f"{bngl_kw}({pat_idx},{','.join(pat_strs)})")
        return rule_mod


class EnergyPatternBlockXML(XMLObj):
    """
    EnergyPatternBlock XML parser, derived from XMLObj. Creates
    an EnergyPatternBlock that contains the energy patterns parsed.
    """

    def __init__(self, xml):
        super().__init__(xml)

    def parse_xml(self, xml):
        block = EnergyPatternBlock()

        if isinstance(xml, list):
            for b in xml:
                # get id & expression
                epid = b["@id"]
                expr = b["@expression"]
                # get pattern
                pattern_node = b["Pattern"]
                pattern = PatternXML(pattern_node).parsed_obj
                block.add_energy_pattern(epid, pattern, expr)
        else:
            # get id & expression
            epid = xml["@id"]
            expr = xml["@expression"]
            # get pattern
            pattern_node = xml["Pattern"]
            pattern = PatternXML(pattern_node).parsed_obj
            block.add_energy_pattern(epid, pattern, expr)

        return block


class BarrierPatternBlockXML(XMLObj):
    """
    BarrierPatternBlock XML parser, derived from XMLObj. Creates
    a BarrierPatternBlock that contains the barrier patterns parsed.
    """

    def __init__(self, xml):
        super().__init__(xml)

    def _parse_side(self, side_xml):
        if side_xml is None:
            return []
        pats = side_xml.get("Pattern")
        if pats is None:
            return []
        if not isinstance(pats, list):
            pats = [pats]
        out = []
        for pat in pats:
            if isinstance(pat, dict) and pat.get("@pattern"):
                out.append(pat["@pattern"])
            else:
                out.append(PatternXML(pat).parsed_obj)
        return out

    def parse_xml(self, xml):
        block = BarrierPatternBlock()
        entries = xml if isinstance(xml, list) else [xml]
        for entry in entries:
            bname = entry.get("@name") or entry.get("@id", "")
            expr = entry["@expression"]
            reactants = self._parse_side(entry.get("ListOfReactantPatterns"))
            products = self._parse_side(entry.get("ListOfProductPatterns"))
            block.add_barrier_pattern(bname, reactants, products, expr)
        return block


class PopulationMapBlockXML(XMLObj):
    """
    PopulationMapBlock XML parser, derived from XMLObj. Creates
    a PopulationMapBlock that contains the population maps parsed.

    Methods
    -------
    resolve_ratelaw(xml)
        parses a rate law XML and returns the rate constant
    """

    def __init__(self, xml):
        super().__init__(xml)

    def parse_xml(self, xml):
        block = PopulationMapBlock()

        if isinstance(xml, list):
            for b in xml:
                # get id
                pmid = b["@id"]
                # get structured species
                struct_spec_node = b["StructuredSpecies"]
                spec_node = struct_spec_node["Species"]
                struct_spec = PatternXML(spec_node).parsed_obj
                # get population species
                pop_spec_node = b["PopulationSpecies"]
                pop_node = pop_spec_node["Species"]
                pop_spec = PatternXML(pop_node).parsed_obj
                # get rate law
                rate_constant = self.resolve_ratelaw(b["RateLaw"])
                block.add_population_map(pmid, struct_spec, pop_spec, rate_constant)
        else:
            # get id
            pmid = xml["@id"]
            # get structured species
            struct_spec_node = xml["StructuredSpecies"]
            spec_node = struct_spec_node["Species"]
            struct_spec = PatternXML(spec_node).parsed_obj
            # get population species
            pop_spec_node = xml["PopulationSpecies"]
            pop_node = pop_spec_node["Species"]
            pop_spec = PatternXML(pop_node).parsed_obj
            # get rate law
            rate_constant = self.resolve_ratelaw(xml["RateLaw"])
            block.add_population_map(pmid, struct_spec, pop_spec, rate_constant)

        return block

    def resolve_ratelaw(self, xml):
        rate_type = xml["@type"]
        if rate_type == "Ele":
            rate_cts_xml = xml["ListOfRateConstants"]
            rate_cts = rate_cts_xml["RateConstant"]["@value"]
        elif rate_type == "Function":
            rate_cts = xml["@name"]
            list_args = xml.get("ListOfArguments")
            if isinstance(list_args, dict) and list_args.get("Argument") is not None:
                raw_args = list_args["Argument"]
                if isinstance(raw_args, list):
                    arg_ids = [arg["@id"] for arg in raw_args if "@id" in arg]
                elif isinstance(raw_args, dict) and "@id" in raw_args:
                    arg_ids = [raw_args["@id"]]
                else:
                    arg_ids = []
                if arg_ids:
                    rate_cts = f"{rate_cts}({','.join(arg_ids)})"
        elif (
            rate_type == "MM"
            or rate_type == "Sat"
            or rate_type == "Hill"
            or rate_type == "Arrhenius"
        ):
            # A function type
            rate_cts = rate_type + "("
            args = xml["ListOfRateConstants"]["RateConstant"]
            if isinstance(args, list):
                for iarg, arg in enumerate(args):
                    if iarg > 0:
                        rate_cts += ","
                    rate_cts += arg["@value"]
            else:
                rate_cts += args["@value"]
            rate_cts += ")"
        else:
            print("don't recognize rate law type")
        return rate_cts


# TODO: Store operations!
class Operation:
    """
    To be used for parsing & storing ListOfOperations information.
    """

    # valid operation types
    valid_ops = [
        "AddBond",
        "DeleteBond",
        "ChangeCompartment",
        "StateChange",
        "Add",
        "Delete",
    ]

    def __init__(self, op_type, op_dict):
        self.op_type = op_type
        self.args = {}
        if op_type in self.valid_ops:
            for key, val in op_dict.items():
                if key.startswith("@"):
                    self.args[key[1:]] = val

    def __str__(self):
        args_str = ", ".join(f'{k}="{v}"' for k, v in self.args.items())
        return f"{self.op_type}({args_str})"

    def __repr__(self):
        return self.__str__()
