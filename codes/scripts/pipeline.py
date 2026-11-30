# used libraries
import importlib
import sys
from pathlib import Path

# lets the pipeline find the other scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import console
import local_models
import run_file


# imports the module of a stage by its key
def load_stage_module(key):
    return importlib.import_module(key)


# keeps the asked stages in the pipeline order
# and returns every stage when none was asked
def normalize_stages(keys):
    if not keys:
        return list(config.STAGE_KEYS)

    wanted = set(keys)
    stages = []
    for key in config.STAGE_KEYS:
        if key in wanted:
            stages.append(key)
    return stages


# returns the asked stages that do not exist
def find_unknown_stages(keys):
    unknown = []
    for key in keys or []:
        if key not in config.STAGE_KEYS:
            unknown.append(key)
    return unknown


# runs each stage in order and stops at the first failure
def run_stages(options, snapshot=True):
    stages = normalize_stages(options.stages)

    # shows the configuration of the run
    console.show_heading("Run configuration")
    console.show_summary(options.describe())

    # loop to run the stages
    done = []
    try:
        for position, key in enumerate(stages, start=1):
            console.show_stage_banner(position, len(stages),
                                      config.STAGE_LABELS.get(key, key))
            config.use_stage(key)
            if not load_stage_module(key).run(options):
                console.show_error(
                    f"Stage '{key}' could not be completed; stopping the pipeline.")
                return False
            done.append(key)
    finally:
        # releases the models even when a stage fails
        config.use_stage(None)
        console.clear_status()
        local_models.release_everything()

    # saves the run in its own folder
    if snapshot and done:
        target = run_file.save(options, done)
        console.show_info(f"Run saved to {target.relative_to(config.BASE_DIR)}/: "
                          f"{run_file.TREE_NAME} and {run_file.PAGE_NAME}.")

        # the later stages of an unfinished run still
        # read what the earlier ones wrote, so I only
        # clean the working files when the last one ran
        if config.STAGE_KEYS[-1] in done:
            run_file.clear_working_state()
            console.show_info(f"Working files removed from {config.RESULT_DIR.name}/.")

    return True


# reads the arguments, checks them and runs the pipeline
def main(argv=None):
    parser = config.build_parser("Extract ontology relations from the papers in papers/.")
    parser.add_argument(
        "stages", nargs="*", metavar="stage",
        help="Stages to run, in any order (default: all of them). "
             f"One or more of: {', '.join(config.STAGE_KEYS)}.",
    )
    arguments = parser.parse_args(argv)

    # checks the names of the stages
    unknown = find_unknown_stages(arguments.stages)
    if unknown:
        console.show_error(f"Unknown stage(s): {', '.join(unknown)}. "
                           f"Valid: {', '.join(config.STAGE_KEYS)}.")
        return 2

    options = config.build_options(arguments, stages=normalize_stages(arguments.stages))

    # runs the stages, the checkpoint lets the user resume later
    try:
        succeeded = run_stages(options)
    except KeyboardInterrupt:
        console.clear_status()
        console.show_warning("Interrupted. Run again to resume from the checkpoint.")
        return 130

    if succeeded:
        console.show_success("Pipeline complete.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
