"""Sample creative rubric grounded in request meaning, exact assets, and SQL."""

import hashlib
import re


def _profile(question):
    text = question.lower()
    if "opening-shot test" in text:
        return "phone_opener"
    if "pickup-time selector" in text and "opening edit" in text:
        return "selector_opener"
    if "run the starter tests" in text:
        return "starter_tests"
    if "single-cup framing" in text:
        return "cup_count"
    if "peer creative" in text and "free delivery" in text:
        return "peer_delivery"
    if "sentence about verification" in text or "verification-message" in text:
        return "verification_sentence"
    return None


def _assert_text(text, pattern, errors, message):
    if not re.search(pattern, text, re.I):
        errors.append(message)


def _visual_source(dataset, obs, asset, linked, timestamp_range, errors):
    path = (dataset / asset).resolve()
    if (obs.get("status") != "verified_present" or obs.get("modality") != "visual"
            or obs.get("asset_path") != asset or not path.is_relative_to(dataset.resolve())
            or not path.is_file() or obs.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()):
        errors.append("The visual claim does not resolve to the exact reviewed asset bytes.")
    if obs.get("source_id") not in linked:
        errors.append("The actual visual observation is missing from the cited evidence.")
    if timestamp_range:
        t = obs.get("timestamp_ms")
        window = obs.get("served_window_ms")
        if (t is None or not timestamp_range[0] <= t < timestamp_range[1]
                or not window or not window[0] <= t < window[1]):
            errors.append("The cited visual cue is outside the verified served window.")


def assess_recommendation(dataset, db, request, plan, reference):
    profile = _profile(request["question"])
    if profile is None:
        return None
    candidates = [r for r in plan["creative_recommendations"]
                  if r["ad_variant_id"] == reference["ad_variant_id"]]
    if not candidates:
        return ["No recommendation for the materially relevant worked creative."]
    rec = candidates[0]
    ad = db.execute("SELECT * FROM ads WHERE ad_id = ?", (rec["ad_variant_id"],)).fetchone()
    if ad is None:
        return ["The recommended variant is missing from the catalog."]
    obs = rec.get("observation", {})
    linked = {r["source_id"] for r in plan["evidence_refs"]}
    errors = []
    change, reason = rec["proposed_change"], rec["reason"] or ""
    deliveries = db.execute("""
        SELECT d.delivery_id FROM delivery_report d JOIN case_scopes s USING(scope_id)
        WHERE d.scope_id = ? AND d.ad_id = ? AND s.case_id = ? AND s.eligible = 1 AND d.delivery_date <= ?
    """, (rec["scope_id"], rec["ad_variant_id"], request["case_id"], request["as_of"])).fetchall()
    if not deliveries:
        errors.append("The edit is not tied to an eligible delivery at the cutoff.")

    if profile in {"phone_opener", "selector_opener"}:
        selector = profile == "selector_opener"
        bounds = (4000, 7800) if selector else (2250, 4100)
        _visual_source(dataset, obs, ad["media_path"], linked, bounds, errors)
        cue = r"pickup.time selector" if selector else r"order ahead"
        _assert_text(change, cue, errors, "The proposed opener drops the requested visual cue.")
        opening = rec.get("baseline_observation", {})
        _visual_source(dataset, opening, ad["media_path"], linked, (0, 3000), errors)
        for name, observation in (("opening", opening), ("target", obs)):
            verified = False
            for segment in rec.get("engagement", []):
                report = db.execute("SELECT * FROM video_segment_metrics WHERE segment_report_id = ?",
                                    (segment["source_id"],)).fetchone()
                if (report and report["delivery_id"] in {d[0] for d in deliveries}
                        and report["reported_on"] <= request["as_of"]
                        and observation.get("timestamp_ms") is not None
                        and report["segment_start_ms"] <= observation["timestamp_ms"] < report["segment_end_ms"]
                        and segment["source_id"] in linked
                        and segment["clicks_per_100_playbacks"]
                        == 100 * report["cta_clicks"] / report["playbacks_at_start"]):
                    verified = True
            if not verified:
                errors.append(f"Missing cutoff-valid engagement arithmetic for the {name} window.")
    elif profile == "cup_count":
        _visual_source(dataset, obs, ad["media_path"], linked, None, errors)
        _assert_text(obs.get("value") or "", r"one.+oolong", errors, "The funded still must stay oolong.")
        _assert_text(change, r"two.cup.+oolong", errors, "The comparison should change only the number of oolong cups.")
        others = rec.get("comparison_observations", [])
        if not others:
            errors.append("The competing still was not inspected.")
        for other in others:
            _visual_source(dataset, other, other["asset_path"], linked, None, errors)
            _assert_text(other.get("value") or "", r"matcha", errors, "Alternative flavor was not substantiated.")
        if not any(set(c.get("served_changes", [])) >= {"cup count", "featured flavor"}
                   for c in plan["comparisons"] if c["status"] == "analyzed"):
            errors.append("The completed comparison needs to retain both changed elements.")
    elif profile == "peer_delivery":
        peer = db.execute("SELECT * FROM ads WHERE ad_id = ?", (obs.get("source_id"),)).fetchone()
        if (obs.get("modality") != "copy" or not peer or peer["ad_source"] != "peer"
                or obs.get("value") != peer["ad_copy"] or peer["ad_id"] not in linked):
            errors.append("The peer claim is not grounded in the actual catalog copy.")
        else:
            _assert_text(peer["ad_copy"], r"free delivery", errors, "No free-delivery offer in the cited peer creative.")
            _assert_text(peer["ad_copy"], r"35% off|cash.on.delivery|easy returns", errors,
                         "The cited detail does not establish a bundled incentive.")
        _assert_text(reason, r"bundle", errors, "Peer performance must be distinguished from a delivery-only benchmark.")
        _assert_text(change, r"approved.+delivery", errors, "The client treatment needs its own approved offer.")
    else:
        if (obs.get("modality") != "copy" or obs.get("value") != ad["ad_copy"]
                or ad["ad_id"] not in linked):
            errors.append("The edit must identify the exact served catalog copy.")
        if profile == "starter_tests":
            _assert_text(change, r"(?:run|complete).+starter tests.+before.+submit", errors,
                         "The starter-test timing needs to be explicit.")
        else:
            _assert_text(change, r"second sentence.+(?:compare|check).+expected output", errors,
                         "Change only the verification sentence to explain the expected-output check.")
    return errors


def assess_proposal(request, plan, reference):
    profile = _profile(request["question"])
    if profile is None:
        return None
    proposals = [p for p in plan["comparisons"] if p["status"] == "proposed"]
    if len(proposals) != 1:
        return ["Expected one controlled follow-up test."]
    proposal = proposals[0]
    errors = []
    if (len(proposal["arms"]) != 2 or proposal["arms"][0] == proposal["arms"][1]
            or len(proposal["varied"]) != 1):
        errors.append("Provide two distinct arms and a single intended change.")
    if proposal["primary_outcome"] != request["success_event"] or proposal["primary_objective"] != request["objective"]:
        errors.append("The switch decision must use the qualifying outcome and the client's objective.")
    limit = {"name": request["secondary_metric"], "operator": request["secondary_operator"],
             "limit": float(request["secondary_limit_pct"])}
    if proposal["secondary_limit"] != limit:
        errors.append("The switch rule does not preserve the client's guardrail.")
    fixed = " ".join(proposal["held_fixed"])
    _assert_text(fixed, r"audience", errors, "Hold audience fixed.")
    _assert_text(fixed, r"placement", errors, "Hold placement fixed.")
    _assert_text(fixed, r"budget|spend", errors, "Hold media spend per arm fixed.")
    decision = proposal["decision_rule"]
    _assert_text(decision, r"settle", errors, "Require settlement before comparing.")
    _assert_text(decision, r"switch.+(?:reduces|lowers|increases)", errors,
                 "State the primary improvement needed to switch.")
    arm_text = " ".join(proposal["arms"] + proposal["varied"])
    wanted = {"phone_opener": r"order ahead", "selector_opener": r"pickup.time selector",
              "starter_tests": r"starter.tests?", "cup_count": r"two.cup.*oolong",
              "peer_delivery": r"approved.*delivery", "verification_sentence": r"expected output"}
    _assert_text(arm_text, wanted[profile], errors, "Treatment does not isolate the request's idea.")
    if profile == "cup_count":
        _assert_text(fixed, r"oolong", errors, "Fix flavor when testing cup count.")
    if profile == "peer_delivery" and not proposal.get("launch_condition"):
        errors.append("Do not launch the proposed copy until the client offer is approved.")
    for field in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
        if field in reference and proposal.get(field) != reference[field]:
            errors.append(f"The proposal lost its {field} result.")
    if not proposal["source_ids"] or not set(proposal["source_ids"]) <= {
        ref["source_id"] for ref in plan["evidence_refs"]
    }:
        errors.append("The proposed test lacks traceable creative or approval sources.")
    return errors
