import os, subprocess
from pathlib import Path
from bionetgen.core.exc import BNGRunError
from bionetgen.core.utils.logging import BNGLogger


class BNGCLI:
    """
    Command Line Interface class to run BNG2.pl on a given
    model.

    Usage: BNGCLI(inp_file, output, bngpath)

    Arguments
    ---------
    inp_file : str
        path to the the BNGL file to run
    output : str
        path to the output folder to run the model in
    bngpath : str
        path to BioNetGen folder where BNG2.pl lives

    Methods
    -------
    run()
        runs the model in the given output folder
    """

    def __init__(
        self,
        inp_file,
        output,
        bngpath,
        suppress=False,
        log_file=None,
        timeout=None,
        app=None,
        bngsim_backend=False,
        bngsim_backend_helper=None,
        bngsim_backend_method=None,
    ):
        self.app = app
        self.logger = BNGLogger(app=self.app)
        self.logger.debug(
            "Setting up BNGCLI object", loc=f"{__file__} : BNGCLI.__init__()"
        )
        if bngsim_backend or bngsim_backend_helper or bngsim_backend_method:
            # PyBioNetGen routed BNGCLI through a BNGsim helper process. BNG3
            # runs BNGsim as a native backend of the modern API instead.
            from bionetgen.core.exc import BNGSimError

            raise BNGSimError(
                "BNGCLI does not route through BNGsim in BNG3; use "
                "bionetgen.load(path).simulate(..., backend='bngsim')"
            )
        self.inp_file = inp_file
        import bionetgen.modelapi.model as mdl

        if isinstance(inp_file, mdl.bngmodel):
            self.is_bngmodel = True
        else:
            self.is_bngmodel = False
            # ensure correct path to the input file
            self.inp_path = os.path.abspath(self.inp_file)
        # pull other arugments out
        if log_file is not None:
            self.log_file = log_file
        else:
            self.log_file = None
        self._set_output(output)
        # sedml_file = sedml
        # Resolve BioNetGen executable path. Historically this code assumed
        # `bngpath` was a directory containing BNG2.pl, but on Windows installs
        # and some deployments we may need to honor $BNGPATH or accept a direct
        # path to BNG2.pl.
        from bionetgen.core.utils.utils import find_BNG_path

        try:
            resolved_dir, resolved_exec = find_BNG_path(bngpath)
        except Exception as e:
            raise AssertionError(
                "BNG2.pl is not found! "
                "Set the BNGPATH environment variable to the BioNetGen folder containing BNG2.pl. "
                f"Details: {e}"
            ) from e

        self.bngpath = resolved_dir
        self.bng_exec = resolved_exec
        if "BNGPATH" in os.environ:
            self.old_bngpath = os.environ["BNGPATH"]
        else:
            self.old_bngpath = None
        if self.bngpath is not None:
            os.environ["BNGPATH"] = self.bngpath
        self.result = None
        self.stdout = "PIPE"
        self.stderr = "STDOUT"
        self.suppress = suppress
        self.timeout = timeout

    def _set_output(self, output):
        self.logger.debug(
            "Setting up output path", loc=f"{__file__} : BNGCLI._set_output()"
        )
        # setting up output area
        self.output = os.path.abspath(output)
        if not os.path.isdir(self.output):
            os.makedirs(self.output, exist_ok=True)

    def run(self):
        try:
            return self._run_impl()
        finally:
            if self.old_bngpath is None:
                os.environ.pop("BNGPATH", None)
            else:
                os.environ["BNGPATH"] = self.old_bngpath

    def _safe_model_bngl_path(self):
        raw_name = str(getattr(self.inp_file, "model_name", "") or "model").strip()
        normalized = raw_name.replace("\\", "/").replace("\x00", "")
        safe_name = os.path.basename(normalized)
        if not safe_name or safe_name in {".", ".."}:
            safe_name = "model"
        fname = (
            safe_name if safe_name.lower().endswith(".bngl") else safe_name + ".bngl"
        )
        output_root = Path(self.output).resolve()
        write_to = (output_root / fname).resolve()
        if not write_to.is_relative_to(output_root):
            raise ValueError(
                f"Unsafe model_name escapes output directory: {raw_name!r}"
            )
        return str(write_to)

    def _run_impl(self):
        self.logger.debug("Running", loc=f"{__file__} : BNGCLI.run()")

        # C++ fast path.  Import availability is the only fallback boundary;
        # parse or execution errors must not silently change engines.
        try:
            from bionetgen import _bionetgen_cpp as _cpp
        except ImportError:
            _cpp = None

        if _cpp is not None:
            import shutil

            # Determine path to run on
            if self.is_bngmodel:
                write_to = self._safe_model_bngl_path()
                with open(write_to, "w") as tfile:
                    tfile.write(str(self.inp_file))
                inp_run_path = write_to
            else:
                copied_inp = os.path.join(self.output, os.path.basename(self.inp_path))
                if os.path.abspath(self.inp_path) != os.path.abspath(copied_inp):
                    shutil.copy2(self.inp_path, copied_inp)
                inp_run_path = copied_inp

            self.logger.debug(
                "Executing via C++ backend", loc=f"{__file__} : BNGCLI.run()"
            )
            if self.log_file is not None or self.timeout is not None:
                from bionetgen.compat._native_process import execute_native

                self.result = None
                self.result = execute_native(
                    inp_run_path,
                    self.output,
                    suppress=self.suppress,
                    timeout=self.timeout,
                    log_file=self.log_file,
                )
                return
            model = _cpp.parse_file(inp_run_path)
            _cpp.execute(model, inp_run_path, verbose=not self.suppress)

            # Load in the result, prioritizing the model that was just run
            from bionetgen.core.tools import BNGResult

            primary_name = (
                self.inp_file.model_name
                if self.is_bngmodel
                else os.path.splitext(os.path.basename(self.inp_path))[0]
            )
            self.result = BNGResult(self.output, primary=primary_name)
            self.result.process_return = 0
            self.result.output = ["Ran successfully via C++ backend"]
            return

        self.logger.debug("C++ backend not available, using explicit legacy Perl path")

        # A missing legacy executable is an error, not a successful empty run.
        if self.bng_exec is None:
            raise BNGRunError(
                [
                    "perl",
                    "BNG2.pl",
                    self.inp_path if not self.is_bngmodel else "<model>",
                ],
                message=(
                    "Neither the in-process BNG3 backend nor the legacy BNG2.pl "
                    "compatibility executable is available."
                ),
            )

        from bionetgen.core.utils.utils import run_command

        try:
            stdout_loc = getattr(subprocess, self.stdout)
        except:
            stdout_loc = subprocess.PIPE
        try:
            stderr_loc = getattr(subprocess, self.stderr)
        except:
            stderr_loc = subprocess.STDOUT
        # run BNG2.pl
        if self.is_bngmodel:
            self.logger.debug(
                "The given model is a bngmodel object", loc=f"{__file__} : BNGCLI.run()"
            )
            self.logger.debug(
                "Writing the model to a file", loc=f"{__file__} : BNGCLI.run()"
            )
            write_to = self._safe_model_bngl_path()
            if os.path.isfile(write_to):
                self.logger.warning(
                    f"Overwriting file {write_to}", loc=f"{__file__} : BNGCLI.run()"
                )
            with open(write_to, "w") as tfile:
                tfile.write(str(self.inp_file))
            command = ["perl", self.bng_exec, write_to]
        else:
            self.logger.debug(
                "The given model is a file", loc=f"{__file__} : BNGCLI.run()"
            )
            fname = os.path.basename(self.inp_path)
            fname = fname.replace(".bngl", "")
            command = ["perl", self.bng_exec, self.inp_path]
        self.logger.debug("Running command", loc=f"{__file__} : BNGCLI.run()")
        rc, out = run_command(
            command, suppress=self.suppress, timeout=self.timeout, cwd=self.output
        )
        if self.log_file is not None:
            self.logger.debug("Setting up log file", loc=f"{__file__} : BNGCLI.run()")

            # Check if the intended log path is a directory (either it exists as a dir, or ends with a separator)
            is_dir = (
                os.path.isdir(self.log_file)
                or self.log_file.endswith(os.sep)
                or (os.altsep and self.log_file.endswith(os.altsep))
            )

            # Resolve absolute/relative paths properly
            full_log_path = os.path.abspath(self.log_file)

            if is_dir:
                fname = os.path.basename(self.inp_path)
                fname = fname.replace(".bngl", "")
                full_log_path = os.path.join(full_log_path, fname + ".log")

            self.logger.debug("Writing log file", loc=f"{__file__} : BNGCLI.run()")
            log_parent = os.path.dirname(full_log_path)
            if not os.path.exists(log_parent):
                os.makedirs(log_parent, exist_ok=True)
            with open(full_log_path, "w") as f:
                f.write("\n".join(out))
        if rc == 0:
            self.logger.debug(
                "Command ran successfully", loc=f"{__file__} : BNGCLI.run()"
            )
            from bionetgen.core.tools import BNGResult

            # load in the result, prioritizing the model that was just run
            primary_name = (
                self.inp_file.model_name
                if self.is_bngmodel
                else os.path.splitext(os.path.basename(self.inp_path))[0]
            )
            self.result = BNGResult(self.output, primary=primary_name)
            self.result.process_return = rc
            self.result.output = out
        else:
            self.logger.error("Command failed to run", loc=f"{__file__} : BNGCLI.run()")
            self.result = None
            if hasattr(out, "stdout"):
                if out.stdout is not None:
                    stdout_str = out.stdout.decode("utf-8")
            else:
                stdout_str = None
            if hasattr(out, "stderr"):
                if out.stderr is not None:
                    stderr_str = out.stderr.decode("utf-8")
            else:
                stderr_str = None
            raise BNGRunError(command, stdout=stdout_str, stderr=stderr_str)
