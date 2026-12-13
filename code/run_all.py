"""
run_all.py  -  run the whole project: every simulation, every figure, every table.

LaTeX calls this automatically (see ising_model.tex), or you can run it yourself:

        python code/run_all.py            # uses saved results if they exist
        python code/run_all.py --force    # repeat all simulations from scratch

Everything printed on the screen is also saved in generated/python_log.txt.
When the run finishes, generated/done.flag is written so that LaTeX knows the
figures are ready and does not run the simulations again on every compile.
(Delete generated/done.flag to make the next LaTeX run start Python again.)
"""

import sys
import time

import three_state
import ising_2d
import iron_nickel
from common import GEN_DIR, N_WORKERS, QUICK


class Tee:
    """Send everything that is printed both to the screen and to a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


if __name__ == "__main__":      # this line is required for multiprocessing on Windows
    (GEN_DIR / "done.flag").unlink(missing_ok=True)       # a new run starts: remove the old flag
    log_file = open(GEN_DIR / "python_log.txt", "w")
    sys.stdout = Tee(sys.__stdout__, log_file)

    start = time.time()
    print(f"Running on {N_WORKERS} CPU threads" + ("  [QUICK TEST MODE]" if QUICK else ""))

    three_state.main()
    ising_2d.main()
    iron_nickel.main()

    minutes = (time.time() - start) / 60
    print(f"All done in {minutes:.1f} minutes.")
    sys.stdout = sys.__stdout__         # stop copying to the log file before closing it
    log_file.close()
    (GEN_DIR / "done.flag").write_text("finished\n")
