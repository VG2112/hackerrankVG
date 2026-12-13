"""Inventory evidence requirements and local availability without allocating spend."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from creative import evaluate_clearance, served_window
from creative_evidence import CreativeInspector, UNKNOWN, VIDEO, asset_paths
from evidence import DEFAULT_DATASET, retrieve_evidence
from request_terms import audit_bounds, cents, request_terms, test_feasibility


def inventory(dataset=DEFAULT_DATASET):
    dataset = Path(dataset).resolve()
    inspector = CreativeInspector(dataset)
    with (dataset / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
        requests = list(csv.DictReader(stream))
    categories = defaultdict(set)
    assets_by_case = {}
    media_types = Counter()
    for request in requests:
        case, question = request["case_id"], request["question"]
        options = retrieve_evidence(request, dataset_dir=dataset)["options"]
        videos = []
        gates = []
        assets = set()
        for option in options:
            paths = asset_paths(option["ad"]["media_path"])
            assets.update(paths)
            if option["eligibility"]["eligible"]:
                if any(Path(p).suffix.lower() in VIDEO for p in paths):
                    videos.append(option)
                gate = evaluate_clearance(request, option, inspector)
                if gate:
                    gates.append((option, gate))
        media_types.update({Path(p).suffix.lower() for p in assets})
        missing = [p for p in sorted(assets) if not (dataset / p).is_file()]
        assets_by_case[case] = {"linked_paths": sorted(assets), "missing_paths": missing}
        if missing:
            categories["missing_linked_asset"].add(case)
        text = " ".join([question, *(g["rule"]["text"] for _, g in gates)])
        patterns = {
            "spoken_audio": r"spoken audio|voice[- ]?over|what (?:the presenter|they) say|listen to",
            "sound_or_silence": r"without sound|\bsilent\b|\baudio\b|voice[- ]?over",
            "captions_or_visible_wording": r"caption|search line|on.screen wording|body copy|first line|overlay",
            "image_crop": r"\bcrop\b|top \d+% of its height|display only the top",
            "copy_language": r"\b(?:telugu|spanish|english)\b|copy language|approved language|translation",
            "peer_or_archive_comparison": r"\bpeer\b|benchmark|reference extract|competitor",
            "gallery_or_card_order": r"gallery|several case colors|dark.red in.hand|exactly one image",
        }
        for category, pattern in patterns.items():
            if re.search(pattern, text, re.I):
                categories[category].add(case)
        if gates:
            categories["binding_creative_requirement"].add(case)
        if any(g["rule"]["kind"] == "served_video" for _, g in gates) or (
            videos and re.search(r"actually played|what played|playback window|actual footage|clip itself|"
                                 r"first seconds|first-second|served video", text, re.I)
        ):
            categories["served_video_window"].add(case)
            if any(not served_window(d) for o in videos for d in o["deliveries"]):
                categories["video_candidate_without_window"].add(case)
        if re.search(r"\bdelivery_\d+\b", question):
            categories["named_delivery_comparison"].add(case)
        for option, gate in gates:
            if gate["status"] == UNKNOWN:
                categories["binding_creative_evidence_unverified"].add(case)
                if (option["primary"]["value"] is not None and option["secondary"]["meets_limit"] is True
                        and option["caps"]["max_spend_usd"] != 0):
                    categories["unverified_creative_with_financially_eligible_candidate"].add(case)
        if "Require zero live-mode misroutes" in question:
            categories["separate_numeric_audit"].add(case)
        quotes = [o["caps"]["ad_limit"]["reason"] for o in options if o["caps"]["ad_limit"]]
        if any("slots are mutually exclusive" in quote for quote in quotes):
            categories["numerical_mutually_exclusive_test_slots"].add(case)
        if "worst-case rate" in question:
            categories["fixed_cohort_worst_case"].add(case)
            if audit_bounds(question) is None:
                categories["numerical_rule_unparsed"].add(case)
        terms = request_terms(question, request["as_of"])
        if re.search(r"The shared cap covers", question, re.I) and not terms["shared_cap"]:
            categories["numerical_rule_unparsed"].add(case)
        if re.search(r"require at least \d+ confirmed outcomes", question, re.I) and terms["minimum"] is None:
            categories["numerical_rule_unparsed"].add(case)
        test = test_feasibility(question, options, cents(request["budget_usd"]), request["as_of"])
        if re.search(r"per arm|setup.*fee|signed (?:New York placement )?quote|signed timeline|"
                     r"price the .+ experiment|signed test inventory|approved slot quotes",
                     question, re.I):
            categories["numerical_test_feasibility"].add(case)
            if not test or test.get("status") == "unavailable" and not test.get("slot_options"):
                categories["numerical_rule_unparsed"].add(case)
            elif test.get("result_deadline") and test.get("fits_deadline") is None:
                categories["numerical_test_timing_unresolved"].add(case)
    recorded = {k: {"count": len(v), "case_ids": sorted(v, key=lambda x: int(x.rsplit("_", 1)[-1]))}
                for k, v in sorted(categories.items())}
    for key in ("spoken_audio", "sound_or_silence", "numerical_rule_unparsed", "numerical_test_timing_unresolved",
                "missing_linked_asset"):
        recorded.setdefault(key, {"count": 0, "case_ids": []})
    return {"requests": len(requests), "categories": recorded, "linked_media_type_case_counts": dict(media_types),
            "per_case_assets": assets_by_case}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.dataset)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v["count"] for k, v in result["categories"].items()}, indent=2))
