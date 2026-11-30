# used libraries
import sys
from pathlib import Path

# lets the stage run alone and still find the other scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import console
import prompts
import relations
import store
import tree


# merges the relations with the same name even when the classes differ
def merge_across_classes(found):
    return relations.merge_by_name(
        found,
        same_class_required=False,
        build_prompt=prompts.build_global_merge_prompt,
        label="Global merge",
    )


# runs the global merge stage and returns True or False
def run(options=None):
    # checks if the disambiguate stage already ran
    if not config.DEDUPLICATED_FILE.exists():
        console.show_error(f"{config.DEDUPLICATED_FILE.name} not found — run the "
                           "'disambiguate' stage first.")
        return False

    # loads the relations without duplicates
    found = store.load_json(config.DEDUPLICATED_FILE, [])
    if not found:
        console.show_error(
            f"{config.DEDUPLICATED_FILE.name} is empty; there is nothing to merge.")
        return False

    # starts the counters and the tree of this stage
    relations.reset_counts()
    tree.begin("merge_global")
    console.show_info(f"Enforcing one relation per name across {len(found)} relation(s)…")

    # merges and saves the result
    final, summary = merge_across_classes(found)
    store.save_json(final, config.GLOBAL_MERGED_FILE)

    # until verify runs, the final file is the result
    # of this stage, and the rejections of an older
    # run no longer describe it, so I remove them
    store.save_json(final, config.FINAL_FILE)
    config.REJECTED_FILE.unlink(missing_ok=True)
    tree.record_layer(final)
    tree.finish()

    # shows the summary
    console.clear_status()
    console.show_success(f"Pipeline result: {len(final)} unique relation(s).")
    console.show_summary([*summary, *relations.build_counts_summary(),
                          ("Saved to", config.GLOBAL_MERGED_FILE.name)])
    return True


if __name__ == "__main__":
    sys.exit(config.run_single_stage(run, "merge_global"))
