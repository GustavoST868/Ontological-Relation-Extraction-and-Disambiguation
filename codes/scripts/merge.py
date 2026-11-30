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


# merges the relations with the same name inside the same class
def merge_duplicates(found):
    return relations.merge_by_name(
        found,
        same_class_required=True,
        build_prompt=prompts.build_merge_prompt,
        label="Merging duplicates",
    )


# runs the merge stage and returns True or False
def run(options=None):
    # checks if the extract stage already ran
    if not config.RAW_FILE.exists():
        console.show_error(
            f"{config.RAW_FILE.name} not found — run the 'extract' stage first.")
        return False

    # loads the raw relations
    found = store.load_lines(config.RAW_FILE)
    if not found:
        console.show_error(f"{config.RAW_FILE.name} is empty; there is nothing to merge.")
        return False

    # starts the counters and the tree of this stage
    relations.reset_counts()
    tree.plant(found)
    tree.begin("merge")
    console.show_info(f"Merging duplicates among {len(found)} raw relation(s)…")

    # merges and saves the result
    merged, summary = merge_duplicates(found)
    store.save_json(merged, config.MERGED_FILE)
    tree.record_layer(merged)
    tree.finish()

    # shows the summary
    console.clear_status()
    console.show_success("Duplicate merge finished.")
    console.show_summary([*summary, *relations.build_counts_summary(),
                          ("Saved to", config.MERGED_FILE.name)])
    return True


if __name__ == "__main__":
    sys.exit(config.run_single_stage(run, "merge"))
