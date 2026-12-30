import copy
import os
import shutil
import tempfile

from bionetgen.core.exc import BNGModelError
from bionetgen.core.utils.logging import BNGLogger

from .bngparser import BNGParser
from .blocks import (
    ActionBlock,
    BarrierPatternBlock,
    CompartmentBlock,
    FunctionBlock,
    MoleculeTypeBlock,
    ObservableBlock,
    ParameterBlock,
    ProtocolBlock,
    RuleBlock,
    SpeciesBlock,
    EnergyPatternBlock,
    PopulationMapBlock,
)


def _default_bng_path():
    try:
        from bionetgen.core.defaults import BNGDefaults

        return BNGDefaults().bng_path
    except Exception:
        return None


def_bng_path = _default_bng_path()


###### CORE OBJECT AND PARSING FRONT-END ######
class bngmodel:
    """
    Main model object and entry point for model API. The goal of this
    object is to generate and read the BNGXML of a given BNGL model
    and give the user a pythonic interface to the resulting model object.

    Usage: bngmodel(bng_model)
           bngmodel(bng_model, BNGPATH)

    Attributes
    ----------
    active_blocks : list[str]
        a list of the blocks that have been parsed in the model
    bngparser : BNGParser
        BNGParser object that's responsible for .bngl file reading and model setup
    model_name : str
        name of the model, generally set from the given BNGL file
    model_path : str
        path to the model file initially given
    recompile : bool
        a tag to keep track if any changes have been made to the model
        via the XML API by the user that requires model recompilation
    changes : dict
        a list of changes the user have made to the model

    Methods
    -------
    reset_compilation_tags()
        resets compilation tags of each block to keep track of any changes the user
        makes to the model via the API
    add_action(action_type, action_args)
        adds the action of action_type with arguments given by the optional keyword
        argument action_args, which is a dictionary where each element
        is of the form "ArgumentName":ArgumentValue
    write_model(model_name)
        write the model in BNGL format to the path given
    setup_simulator(sim_type)
        sets up a simulator in bngmodel.simulator where the only current supported
        type of simulator is libRR for libRoadRunner simulator.
    add_block(BlockObject)
        adds a given block object (e.g. ParametersBlock) to the model
    add_empty_block(block_type)
        adds an empty block of type block_type to the model where block_type can be one of: "parameters",
        "compartments", "molecule_types", "species", "observables", "functions", "energy_patterns",
        "population_maps", "rules", "reaction_rules", "actions".
    """

    def __init__(
        self,
        bngl_model,
        BNGPATH=def_bng_path,
        generate_network=False,
        suppress=True,
        verbose=False,
    ):
        self.logger = BNGLogger()
        self.active_blocks = []
        # We want blocks to be printed in the same order every time
        self._block_order = [
            "parameters",
            "compartments",
            "molecule_types",
            "species",
            "observables",
            "functions",
            "energy_patterns",
            "barrier_patterns",
            "population_maps",
            "rules",
            "protocol",
            "actions",
        ]
        self.model_name = ""
        self.model_path = bngl_model
        self.verbose = verbose
        self.bngparser = BNGParser(
            bngl_model,
            BNGPATH=BNGPATH,
            generate_network=generate_network,
            suppress=suppress,
        )
        self.bngparser.parse_model(self)
        self._sync_native_rule_metadata()
        for block in self._block_order:
            if block not in self.active_blocks:
                self.add_empty_block(block)
        # Check to see if there are no active blocks
        # If not, model is most likely not in BNGL format
        if not self.active_blocks:
            # TODO: consider raising a BNGModelError() here
            # raise BNGModelError(
            #                 self.model_path,
            #                 message="WARNING: No active blocks. Please ensure model is in proper BNGL or BNG-XML format",
            #             )
            self.logger.warning(
                "No active blocks. Please ensure model is in proper BNGL or BNG-XML format",
                loc=f"{__file__} : bngmodel.__init__()",
            )

    def _sync_native_rule_metadata(self):
        """Preserve rule-level delay / NonConsuming metadata dropped by legacy XML parsing."""
        if not hasattr(self, "rules") or not self.rules.items:
            return
        model_path = self.model_path
        if not model_path or not isinstance(model_path, (str, os.PathLike)):
            return
        path_str = os.fspath(model_path)
        is_file = os.path.isfile(path_str)
        if is_file and path_str.lower().endswith(".xml"):
            return
        is_inline_bngl = (
            not is_file
            and isinstance(model_path, str)
            and not path_str.lstrip().startswith("<")
            and ("begin model" in path_str or "\n" in path_str)
        )
        if not is_file and not is_inline_bngl:
            return
        try:
            from bionetgen.model import _cpp

            if _cpp is None:
                return
            cpp_model = (
                _cpp.parse_file(path_str) if is_file else _cpp.parse_string(path_str)
            )
        except Exception:
            return
        cpp_rules = list(getattr(cpp_model, "reaction_rules", []))
        if not any(
            getattr(r, "has_delay", False) or getattr(r, "is_non_consuming", False)
            for r in cpp_rules
        ):
            return
        by_label = {}
        for idx, cpp_rule in enumerate(cpp_rules, start=1):
            label = str(getattr(cpp_rule, "label", "")).rstrip(":")
            if label:
                by_label[label] = cpp_rule
            rname = str(getattr(cpp_rule, "rule_name", ""))
            if rname:
                by_label.setdefault(rname, cpp_rule)
            by_label.setdefault(f"Rule{idx}", cpp_rule)
            by_label.setdefault(f"R{idx}", cpp_rule)
        rule_items = list(self.rules.items.items())
        for idx, (key, rule_obj) in enumerate(rule_items):
            cpp_rule = by_label.get(str(key)) or (
                cpp_rules[idx] if idx < len(cpp_rules) else None
            )
            if cpp_rule is None:
                continue
            if getattr(cpp_rule, "has_delay", False):
                delay_expr = getattr(cpp_rule, "delay_expression", None)
                if delay_expr:
                    rule_obj._delay_expression = str(delay_expr)
            if getattr(cpp_rule, "is_non_consuming", False):
                rule_obj._is_non_consuming = True

    @property
    def recompile(self):
        recompile = False
        for block in self.active_blocks:
            recompile = recompile or getattr(self, block)._recompile
        return recompile

    # TODO: Ensure this works when you edit attributes
    @property
    def changes(self):
        changes = {}
        for block in self.active_blocks:
            changes[block] = getattr(self, block)._changes
        return changes

    def __str__(self):
        """
        write the model to str
        """
        model_lines = []
        # gotta check for "before model" type actions
        if hasattr(self, "actions"):
            ablock = self.actions
            if len(ablock.before_model) > 0:
                for baction in ablock.before_model:
                    model_lines.append(str(baction) + "\n")
        model_lines.append("begin model\n")
        for block in self._block_order:
            # ensure we didn't get new items into a
            # previously inactive block, if we did
            # add them to the active blocks
            if hasattr(self, block):
                if len(getattr(self, block)) > 0:
                    if block not in self.active_blocks:
                        self.active_blocks.append(block)
                # if we removed items from a block and
                # it's now empty, we want to remove it
                # from the active blocks
                elif len(getattr(self, block)) == 0 and block in self.active_blocks:
                    self.active_blocks.remove(block)
            # print only the active blocks
            if block in self.active_blocks:
                if block not in ("actions",) and len(getattr(self, block)) > 0:
                    model_lines.append(str(getattr(self, block)))
        model_lines.append("\nend model\n\n")
        if "actions" in self.active_blocks:
            model_lines.append(str(self.actions))
        return "".join(model_lines)

    def __repr__(self):
        return self.model_name

    def __iter__(self):
        active_ordered_blocks = [
            getattr(self, i) for i in self._block_order if i in self.active_blocks
        ]
        return active_ordered_blocks.__iter__()

    def add_block(self, block):
        """
        Adds the given block object to the model, uses the
        name of the block object to determine what block it is
        """
        bname = block.name.replace(" ", "_")
        if bname == "reaction_rules":
            bname = "rules"
        if bname == "protocol":
            self.add_protocol_block(block)
            return
        try:
            block_adder = getattr(self, "add_{}_block".format(bname))
            block_adder(block)
        except AttributeError as exc:
            raise BNGModelError(
                self.model_path, message=f"Block type {bname} is not supported."
            ) from exc

    def add_empty_block(self, block_name):
        """
        Makes an empty block object from a given block name and
        adds it to the model object.
        """
        bname = block_name.replace(" ", "_")
        if bname == "reaction_rules":
            bname = "rules"
        if bname == "protocol":
            self.add_protocol_block()
            return
        try:
            block_adder = getattr(self, "add_{}_block".format(bname))
            block_adder()
        except AttributeError as exc:
            raise BNGModelError(
                self.model_path, message=f"Block type {bname} is not supported."
            ) from exc

    def add_parameters_block(self, block=None):
        """
        Adds a parameters block to the model object.
        """
        if block is not None:
            if not isinstance(block, ParameterBlock):
                self.logger.error(
                    "The block is not a ParameterBlock.",
                    loc=f"{__file__} : bngmodel.add_parameters_block()",
                )
                raise BNGModelError(self, message="The block is not a ParameterBlock.")
            self.parameters = block
            if "parameters" not in self.active_blocks:
                self.active_blocks.append("parameters")
            else:
                self.logger.warning(
                    "Network already has parameters block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_parameters_block()",
                )
        else:
            self.parameters = ParameterBlock()

    def add_compartments_block(self, block=None):
        """
        Adds a compartments block to the model object.
        """
        if block is not None:
            if not isinstance(block, CompartmentBlock):
                self.logger.error(
                    "The block is not a CompartmentBlock.",
                    loc=f"{__file__} : bngmodel.add_compartments_block()",
                )
                raise BNGModelError(
                    self, message="The block is not a CompartmentBlock."
                )
            self.compartments = block
            if "compartments" not in self.active_blocks:
                self.active_blocks.append("compartments")
            else:
                self.logger.warning(
                    "Network already has compartments block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_compartments_block()",
                )
        else:
            self.compartments = CompartmentBlock()

    def add_molecule_types_block(self, block=None):
        """
        Adds a molecule types block to the model object.
        """
        if block is not None:
            if not isinstance(block, MoleculeTypeBlock):
                self.logger.error(
                    "The block is not a MoleculeTypeBlock.",
                    loc=f"{__file__} : bngmodel.add_molecule_types_block()",
                )
                raise BNGModelError(
                    self, message="The block is not a MoleculeTypeBlock."
                )
            self.molecule_types = block
            if "molecule_types" not in self.active_blocks:
                self.active_blocks.append("molecule_types")
            else:
                self.logger.warning(
                    "Network already has molecule_types block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_molecule_types_block()",
                )
        else:
            self.molecule_types = MoleculeTypeBlock()

    def add_species_block(self, block=None):
        """
        Adds a species block to the model object.
        """
        if block is not None:
            if not isinstance(block, SpeciesBlock):
                self.logger.error(
                    "The block is not a SpeciesBlock.",
                    loc=f"{__file__} : bngmodel.add_species_block()",
                )
                raise BNGModelError(self, message="The block is not a SpeciesBlock.")
            self.species = block
            if "species" not in self.active_blocks:
                self.active_blocks.append("species")
            else:
                self.logger.warning(
                    "Network already has species block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_species_block()",
                )
        else:
            self.species = SpeciesBlock()

    def add_observables_block(self, block=None):
        """
        Adds an observable block to the model object.
        """
        if block is not None:
            if not isinstance(block, ObservableBlock):
                self.logger.error(
                    "The block is not a ObservableBlock.",
                    loc=f"{__file__} : bngmodel.add_observables_block()",
                )
                raise BNGModelError(self, message="The block is not a ObservableBlock.")
            self.observables = block
            if "observables" not in self.active_blocks:
                self.active_blocks.append("observables")
            else:
                self.logger.warning(
                    "Network already has observables block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_observables_block()",
                )
        else:
            self.observables = ObservableBlock()

    def add_functions_block(self, block=None):
        """
        Adds a functions block to the model object.
        """
        if block is not None:
            if not isinstance(block, FunctionBlock):
                self.logger.error(
                    "The block is not a FunctionBlock.",
                    loc=f"{__file__} : bngmodel.add_functions_block()",
                )
                raise BNGModelError(self, message="The block is not a FunctionBlock.")
            self.functions = block
            if "functions" not in self.active_blocks:
                self.active_blocks.append("functions")
            else:
                self.logger.warning(
                    "Network already has functions block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_functions_block()",
                )
        else:
            self.functions = FunctionBlock()

    def add_rules_block(self, block=None):
        """
        Adds a rules block to the model object.
        """
        if block is not None:
            if not isinstance(block, RuleBlock):
                self.logger.error(
                    "The block is not a RuleBlock.",
                    loc=f"{__file__} : bngmodel.add_rules_block()",
                )
                raise BNGModelError(self, message="The block is not a RuleBlock.")
            self.rules = block
            if "rules" not in self.active_blocks:
                self.active_blocks.append("rules")
            else:
                self.logger.warning(
                    "Network already has rules block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_rules_block()",
                )
        else:
            self.rules = RuleBlock()

    def add_energy_patterns_block(self, block=None):
        """
        Adds an energy patterns block to the model object.
        """
        if block is not None:
            if not isinstance(block, EnergyPatternBlock):
                self.logger.error(
                    "The block is not a EnergyPatternBlock.",
                    loc=f"{__file__} : bngmodel.add_energy_patterns_block()",
                )
                raise BNGModelError(
                    self, message="The block is not a EnergyPatternBlock."
                )
            self.energy_patterns = block
            if "energy_patterns" not in self.active_blocks:
                self.active_blocks.append("energy_patterns")
            else:
                self.logger.warning(
                    "Network already has energy_patterns block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_energy_patterns_block()",
                )
        else:
            self.energy_patterns = EnergyPatternBlock()

    def add_barrier_patterns_block(self, block=None):
        """
        Adds a barrier patterns block to the model object.
        """
        if block is not None:
            if not isinstance(block, BarrierPatternBlock):
                self.logger.error(
                    "The block is not a BarrierPatternBlock.",
                    loc=f"{__file__} : bngmodel.add_barrier_patterns_block()",
                )
                raise BNGModelError(
                    self, message="The block is not a BarrierPatternBlock."
                )
            self.barrier_patterns = block
            if "barrier_patterns" not in self.active_blocks:
                self.active_blocks.append("barrier_patterns")
            else:
                self.logger.warning(
                    "Network already has barrier_patterns block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_barrier_patterns_block()",
                )
        else:
            self.barrier_patterns = BarrierPatternBlock()

    def add_population_maps_block(self, block=None):
        """
        Adds a population maps block to the model object.
        """
        if block is not None:
            if not isinstance(block, PopulationMapBlock):
                self.logger.error(
                    "The block is not a PopulationMapBlock.",
                    loc=f"{__file__} : bngmodel.add_population_maps_block()",
                )
                raise BNGModelError(
                    self, message="The block is not a PopulationMapBlock."
                )
            self.population_maps = block
            if "population_maps" not in self.active_blocks:
                self.active_blocks.append("population_maps")
            else:
                self.logger.warning(
                    "Network already has population_maps block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_population_maps_block()",
                )
        else:
            self.population_maps = PopulationMapBlock()

    def add_protocol_block(self, block=None):
        """
        Adds a protocol block to the model object.
        """
        if block is not None:
            if not isinstance(block, ProtocolBlock):
                self.logger.error(
                    "The block is not a ProtocolBlock.",
                    loc=f"{__file__} : bngmodel.add_protocol_block()",
                )
                raise BNGModelError(self, message="The block is not a ProtocolBlock.")
            self.protocol = block
            if "protocol" not in self.active_blocks:
                self.active_blocks.append("protocol")
            else:
                self.logger.warning(
                    "Network already has protocol block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_protocol_block()",
                )
        else:
            self.protocol = ProtocolBlock()

    def add_actions_block(self, block=None):
        """
        Adds an actions block to the model object.
        """
        if block is not None:
            if not isinstance(block, ActionBlock):
                self.logger.error(
                    "The block is not a ActionBlock.",
                    loc=f"{__file__} : bngmodel.add_actions_block()",
                )
                raise BNGModelError(self, message="The block is not a ActionBlock.")
            self.actions = block
            if "actions" not in self.active_blocks:
                self.active_blocks.append("actions")
            else:
                self.logger.warning(
                    "Network already has actions block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_actions_block()",
                )
        else:
            self.actions = ActionBlock()

    def reset_compilation_tags(self):
        """
        This function resets all internal tags used for keeping
        track of changes done to a model after it's loaded. Resetting
        these tags will remove all history of changes.
        """
        for block in self.active_blocks:
            getattr(self, block).reset_compilation_tags()

    def add_action(self, action_type, action_args=None):
        """
        Adds an action to the actions block of the model object.
        If an actions block doesn't exist, this will make an empty
        actions block and append the action to the block.

        Arguments
        ---------
        action_type: str
            the type of action being added
        action_args: dict
            a dictionary where the key is the argument type and the value
            is the value of that argument.
        """
        if action_args is None:
            action_args = {}
        # add actions block and to active list
        if not hasattr(self, "actions"):
            self.actions = ActionBlock()
            if "actions" not in self.active_blocks:
                self.active_blocks.append("actions")
            else:
                self.logger.warning(
                    "Network already has actions block, replacing the old one",
                    loc=f"{__file__} : bngmodel.add_actions_block()",
                )
        self.actions.add_action(action_type, action_args)

    def write_model(self, file_name):
        """
        write the model to file
        """
        with open(file_name, "w") as f:
            f.write(str(self))

    def setup_simulator(self, sim_type="libRR"):
        """
        Sets up a simulator attribute that is a generic front-end
        to all other simulators. At the moment only libroadrunner
        is supported
        """
        if sim_type == "libRR":
            # we need to add writeSBML action for now
            curr_actions = copy.deepcopy(self.actions)
            self.actions.clear_actions()
            self.add_action("generate_network", {"overwrite": 1})
            self.add_action("writeSBML", {})
            # temporary folder instead to make it work
            # with windows
            try:
                tmp_folder = tempfile.mkdtemp()
                sbml_name = os.path.join(tmp_folder, f"{self.model_name}_sbml.xml")
                # write the sbml
                with open(sbml_name, "w+") as f:
                    if not (
                        self.bngparser.bngfile.write_xml(
                            f, xml_type="sbml", bngl_str=str(self)
                        )
                    ):
                        raise BNGModelError(
                            self.model_path,
                            message="SBML couldn't be generated for libRR simulator",
                        )
                self.actions.clear_actions()
                # get the simulator
                import bionetgen as bng

                self.simulator = bng.sim_getter(model_file=sbml_name, sim_type=sim_type)
                # let's deal with observables here
                selections = ["time"] + list(self.observables)
                self.simulator.simulator.timeCourseSelections = selections
            finally:
                shutil.rmtree(tmp_folder, ignore_errors=True)
                self.actions = curr_actions
        elif sim_type == "cpy":
            # get the simulator
            import bionetgen as bng

            self.simulator = bng.sim_getter(model_file=self, sim_type=sim_type)
            return self.simulator
        else:
            print('Sim type {} is not recognized, only libroadrunner \
                   is supported currently by passing "libRR" to \
                   sim_type keyword argument'.format(sim_type))
            return None
        # for now we return the underlying simulator
        return self.simulator.simulator

    def export_sympy_odes(
        self,
        out_dir=None,
        mex_suffix="mex",
        keep_files=False,
        timeout=None,
        suppress=True,
    ):
        """Generate SymPy ODEs by running writeMexfile via BNG2.pl."""
        from .sympy_odes import export_sympy_odes

        return export_sympy_odes(
            self,
            out_dir=out_dir,
            mex_suffix=mex_suffix,
            keep_files=keep_files,
            timeout=timeout,
            suppress=suppress,
        )


###### CORE OBJECT AND PARSING FRONT-END ######
