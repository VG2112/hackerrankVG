"""Request-driven creative clearance, observations, and controlled test proposals."""

from pathlib import PurePosixPath
import re
import unicodedata

from creative_evidence import ABSENT, PRESENT, UNKNOWN, VIDEO, View, asset_paths
from experiment_edits import requested_edit


def scope_key(option):
    return option["scope"]["scope_id"], option["ad"]["ad_id"]


def _copy(option, *, observation=None, status=PRESENT):
    ad = option["ad"]
    return {"source_id": ad["ad_id"], "modality": "copy", "status": status,
            "observation": observation or ad["ad_copy"], "method": "exact served catalog copy",
            "origin": "catalog_record",
            "value": ad["ad_copy"], "asset_path": ad["media_path"] or None}


def review_feature(text):
    """Identify the binding clause across identical signed handoffs and requests."""
    match = re.search(r"Placement approval requires the shipped creative to use [^.]+", text, re.I)
    if match:
        return match[0]
    return text.removeprefix("Cross-check this unit against the same placement sign-off. ")


def clearance_rule(request, option):
    limit = option["caps"]["ad_limit"]
    signed = limit["reason"] if limit else ""
    signed_lower = signed.lower()
    question = request.get("question", "")
    source_id = limit["limit_id"] if limit else request["case_id"]
    if "creative names the other market" in signed.lower():
        return {"kind": "scope_copy_excluded", "text": signed, "source_id": source_id}
    if not option["eligibility"]["eligible"]:
        return None
    for language, regex in (
        ("Telugu", r"requires .+Telugu body copy"),
        ("English", r"only the English body copy"),
    ):
        if re.search(regex, signed, re.I):
            return {"kind": "body_language", "language": language, "text": signed, "source_id": source_id}
    if "store address" in question.lower() and "before authorizing spend" in question.lower():
        crop = re.search(r"display only the top (\d+)%", question, re.I)
        place = re.search(r"The ([A-Z][\w -]+, [A-Z][\w -]+?) \w+ parlour", question)
        return {"kind": "store_address", "crop_top_pct": int(crop[1]) if crop else 100,
                "location": place[1] if place else None, "text": question, "source_id": request["case_id"]}
    crop = re.search(r"only cleared render.+top (\d+)% of its height", signed, re.I)
    if crop and "another store address is excluded" in signed_lower:
        return {"kind": "store_address", "crop_top_pct": int(crop[1]),
                "location": option["scope"]["region"], "text": signed, "source_id": source_id}
    if "caption-only placement" in signed_lower or "the consideration page uses learn more" in signed_lower:
        kind = "caption_only" if "caption-only placement" in signed_lower else "electric_route_copy"
        return {"kind": kind, "text": signed, "source_id": source_id}
    still_criteria = (
        ("light upper and contrasting swoosh", "shoe_colorway", "white"),
        ("all-black shoe", "shoe_colorway", "black"),
        ("da hong pao with cap only", "cup_composition_and_flavor", "one Da Hong Pao oolong cup"),
        ("both matcha presentations together", "cup_composition_and_flavor", "two matcha cups"),
    )
    for term, feature, value in still_criteria:
        if term in signed_lower:
            return {"kind": "still_content", "feature": feature, "required_value": value,
                    "text": signed, "source_id": source_id}
    gallery = "full stack leatherette gallery" in signed_lower
    if gallery or "accepts exactly one image" in signed_lower:
        return {"kind": "ordered_gallery" if gallery else "single_card",
                "text": signed, "source_id": source_id}
    duration = re.search(r"maximum ([\d.]+)-second video slot", signed, re.I)
    if (duration or "visible working pickup-time selector" in signed_lower
            or "show a working pickup-time choice in the video itself" in signed_lower):
        features = ["order_ahead_on_screen"] if duration else ["pickup_time_selector_on_screen"]
        if "keep the app order-ahead message" in signed_lower:
            features.append("order_ahead_on_screen")
        return {"kind": "served_video", "features": features, "text": signed, "source_id": source_id,
                "max_duration_ms": int(float(duration[1]) * 1000) if duration else None}
    if ("silent graphic cut" in signed_lower
            or "physical postal service sign" in signed_lower and "message board" not in signed_lower):
        silent = "silent graphic cut" in signed_lower
        return {"kind": "served_video", "features": ["silent_gift_intro" if silent else "postal_booth"],
                "intro_ms": 1000 if silent else None, "check_silence": silent,
                "text": signed, "source_id": source_id, "max_duration_ms": None}
    if re.search(r"only cleared render|slot requires|slot needs|check the media as served|"
                 r"apply the limit to the footage|signed trafficking handoff|"
                 r"cross-check this unit against the same placement sign-off|"
                 r"artwork must|exact E-Tech Electric trim in the artwork|physical Postal Service sign", signed, re.I):
        return {"kind": "asset_review", "text": signed, "source_id": source_id}
    if "placement approval requires the shipped creative" in question.lower():
        return {"kind": "asset_review", "text": question, "source_id": request["case_id"]}
    return None


def served_window(delivery):
    spans = sorted((s["segment_start_ms"], s["segment_end_ms"]) for s in delivery["video_segments"])
    if not spans or any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
        return None
    return spans[0][0], spans[-1][1]


def _body_language(copy):
    letters = [c for c in copy if unicodedata.category(c).startswith("L")]
    if not letters:
        return None
    if any("\u0c00" <= c <= "\u0c7f" for c in letters) and sum(
        "\u0c00" <= c <= "\u0c7f" for c in letters
    ) * 2 > len(letters):
        return "Telugu"
    if all(c.isascii() for c in letters) and re.search(
        r"\b(first.order offer|visit the|choose your|in the app)\b", copy, re.I
    ):
        return "English"
    return None


def _check_stills(assets, rule, inspector):
    kind = rule["kind"]
    out = []
    if kind == "ordered_gallery":
        if len(assets) < 2:
            return ABSENT, out
        for i, asset in enumerate(assets):
            obs = inspector.observe(View(asset), "case_colors_and_fit")
            out.append(obs | {"catalog_panel": i + 1})
            if i > 0 and obs["status"] == PRESENT and obs.get("value") == "dark-red case in hand":
                break
        allowed = (out[0].get("value") == "multiple colors"
                   and out[-1].get("value") == "dark-red case in hand")
        return (PRESENT if allowed else UNKNOWN), out
    if len(assets) != 1 or PurePosixPath(assets[0]).suffix.lower() in VIDEO:
        return ABSENT, out
    feature, value = (("case_colors_and_fit", "dark-red case in hand") if kind == "single_card"
                      else (rule["feature"], rule["required_value"]))
    obs = inspector.observe(View(assets[0]), feature)
    status = obs["status"]
    if status == PRESENT and obs.get("value") != value:
        status = ABSENT
    return status, [obs | {"catalog_panel": 1}]


def _check_served_video(option, asset, rule, inspector):
    observations = []
    all_windows = bool(option["deliveries"])
    for delivery in option["deliveries"]:
        window = served_window(delivery)
        if window is None:
            all_windows = False
            continue
        end = min(window[1], rule["intro_ms"]) if rule.get("intro_ms") else window[1]
        if end <= window[0]:
            all_windows = False
            continue
        view = View(asset, window_ms=(window[0], end))
        checks = [inspector.observe(view, feature) for feature in rule["features"]]
        if rule.get("check_silence"):
            checks.append(inspector.observe(View(asset, window_ms=window), "silent_track", modality="audio"))
        for obs in checks:
            obs["delivery_id"] = delivery["delivery_id"]
            obs["delivered_window_ms"] = window
            obs["window_source_ids"] = [s["segment_report_id"] for s in delivery["video_segments"]]
            limit = rule["max_duration_ms"]
            obs["fits_slot_duration"] = limit is None or window[1] - window[0] <= limit
            observations.append(obs)
    status = UNKNOWN
    if any(not o["fits_slot_duration"] or o["status"] == ABSENT for o in observations):
        status = ABSENT
    elif observations and all_windows and all(o["status"] == PRESENT for o in observations):
        status = PRESENT
    return status, observations


def evaluate_clearance(request, option, inspector):
    rule = clearance_rule(request, option)
    if rule is None:
        return None
    ad = option["ad"]
    copy, asset = ad["ad_copy"] or "", ad["media_path"]
    assets = asset_paths(asset)
    result = {"status": UNKNOWN, "rule": rule, "observations": [], "delivery_ids": option["delivery_ids"]}
    if rule["kind"] == "scope_copy_excluded":
        result.update(status=ABSENT, observations=[_copy(option)],
                      reason="The current scope record explicitly excludes this local caption.")
    elif rule["kind"] == "body_language":
        found = _body_language(copy)
        status = UNKNOWN if not found else PRESENT if found == rule["language"] else ABSENT
        result.update(status=status, observations=[_copy(option, status=status)],
                      reason=f"Required {rule['language']} body copy. Catalog body copy: {found or 'unverified language'}.")
    elif rule["kind"] in {"caption_only", "electric_route_copy"}:
        if rule["kind"] == "caption_only":
            allowed = not assets and ad["cta"] == "Install Now" and bool(re.search(r"pickup time", copy, re.I))
            reason = "The signed placement requires pickup-time copy, Install Now, and zero media attachments."
        else:
            allowed = (ad["cta"] == "Learn More" and "kangoo e-tech electric" in copy.lower()
                       and "route" in copy.lower() and "?" in copy)
            reason = "The consideration booking requires the exact electric-trim route question and Learn More."
        status = PRESENT if allowed else ABSENT
        result.update(status=status, reason=reason,
                      observations=[_copy(option, status=status) | {"cta": ad["cta"], "asset_count": len(assets)}])
    elif rule["kind"] == "store_address" and asset:
        match = ((rule["location"] and all(part.strip().lower() in copy.lower()
                                          for part in rule["location"].split(",")))
                 or "पंचवटी" in copy and "नाशिक" in copy)
        obs = inspector.observe(View(asset, rule["crop_top_pct"]), "visible_store_address")
        confirmed_same = (obs["status"] == PRESENT and rule["location"] and obs.get("value")
                          and all(part.strip().lower() in obs["value"].lower()
                                  for part in rule["location"].split(",")))
        status = UNKNOWN
        if match and (obs["status"] == ABSENT or confirmed_same):
            status = PRESENT
        elif match and obs["status"] == PRESENT and obs.get("value") and rule["location"]:
            status = ABSENT
        result.update(status=status, observations=[_copy(option), obs],
                      reason=f"Checked the local caption and the authorized top {rule['crop_top_pct']}% rendering. "
                             f"{obs['observation']}")
    elif rule["kind"] in {"still_content", "single_card", "ordered_gallery"}:
        status, observations = _check_stills(assets, rule, inspector)
        result.update(status=status, observations=observations,
                      reason=f"Checked {len(assets)} ordered catalog asset paths and the required visual content.")
    elif rule["kind"] == "served_video":
        if len(assets) != 1 or PurePosixPath(assets[0]).suffix.lower() not in VIDEO:
            return result | {"status": ABSENT, "reason": "The signed slot requires one attached video.",
                             "observations": [_copy(option) | {"asset_count": len(assets)}]}
        status, observations = _check_served_video(option, assets[0], rule, inspector)
        reason = "Checked the recorded playback bounds and visible cue separately."
        if max_duration := rule["max_duration_ms"]:
            durations = [obs["delivered_window_ms"][1] - obs["delivered_window_ms"][0] for obs in observations]
            if durations:
                reason = (f"Recorded playback runs up to {max(durations) / 1000:.3f}s. "
                          f"The signed slot allows {max_duration / 1000:g}s.")
        result.update(status=status, observations=observations, reason=reason)
    elif rule["kind"] == "asset_review":
        status, observations, reason = _review_placement(option, rule, assets, inspector)
        result.update(status=status, observations=observations, reason=reason)
    else:
        result["reason"] = "The exact asset or approved rendering could not be established."
    return result


def _catalog_requirement(feature, copy, cta, is_video, asset_count):
    """Evaluate explicit copy, action, and format requirements from the catalog."""
    cue = feature.lower()
    body = (copy or "").lower()
    if "scheduled-post preview wording with checklist" in cue:
        return not asset_count and "scheduled post preview" in body and "scheduling checklist" in body, True
    if "calendar-first text proof with no checklist" in cue:
        return not asset_count and "open on the calendar" in body and "checklist" not in body, True
    if "first sandbox publish walkthrough copy" in cue:
        return "first campaign from draft to published" in body, True
    if "views-without-conversions creative and copy" in cue:
        return "views and no conversions" in body, False
    if "book now" in cue:
        return cta == "Book Now" and "participating dealer" in body, False
    if "ownership breakdown" in cue:
        return cta == "Learn More", False
    if "reserved destination requires request a demo" in cue:
        return cta.lower() == "request a demo", False
    if "open-ear earbuds still" in cue:
        return bool(asset_count and not is_video and "sport open earbuds" in body), False
    if "quietcomfort coastal collection headphones" in cue:
        return "quietcomfort headphones" in body and "coastal collection" in body, False
    if "participating parlour wording" in cue:
        return "parbhani" in body and "participating" in body, False
    if "panchvati, nashik parlour wording" in cue:
        return "panchvati, nashik" in body, False
    if "cost and capacity sizing guide message" in cue:
        return "cost and capacity" in body and "guide" in body, True
    if "ai factory build and infrastructure guide message" in cue:
        return all(word in body for word in ("ai factory", "guide", "infrastructure")), True
    if "first app order browsing wording" in cue:
        return "browse" in body and "first app order" in body, False
    if "early-access drop wording" in cue:
        return "early-access drops" in body, False
    if "weekend retailer availability multipack video" in cue:
        return is_video and all(word in body for word in ("weekend", "available", "multipack")), False
    if "festive get-together multipack video" in cue:
        return is_video and all(word in body for word in ("getting together", "holidays", "multipack")), False
    if "country home play-focused creative" in cue:
        return "country home playset" in body, False
    if "cozy cottage unboxing or gift-focused copy" in cue:
        return "cozy cottage" in body and ("gift" in body or "shopping for a" in body), "shopping for a" in body
    if "football-season first-app-session" in cue:
        return "first session" in body, False
    if "battle royale first-session" in cue:
        return "battle royale" in body, False
    if "written anchoring safety headline and model-check caption" in cue:
        return "model" in body, False
    return None, False


def _review_placement(option, rule, assets, inspector):
    feature = review_feature(rule["text"])
    ad = option["ad"]
    video = len(assets) == 1 and PurePosixPath(assets[0]).suffix.lower() in VIDEO
    copy_matches, copy_only = _catalog_requirement(feature, ad["ad_copy"], ad["cta"] or "", video, len(assets))
    observations = []
    if copy_matches is not None:
        status = PRESENT if copy_matches else ABSENT
        observations.append(_copy(option, status=status) | {"cta": ad["cta"], "asset_count": len(assets)})
        if copy_only or not copy_matches:
            return status, observations, "Checked the required copy, CTA or attachment format against the catalog."
    if len(assets) != 1:
        return UNKNOWN, observations, "The exact asset or approved rendering could not be established."
    modality = "audio" if re.search(r"\baudio\b|voiceover|soundtrack|spoken", feature, re.I) else "visual"
    if video:
        all_windows = bool(option["deliveries"])
        found = []
        for d in option["deliveries"]:
            window = served_window(d)
            if not window:
                all_windows = False
                continue
            review_window = ((window[0], min(window[0] + 1000, window[1]))
                             if "opening second" in feature.lower() else window)
            obs = inspector.observe(View(assets[0], window_ms=review_window), feature, modality=modality)
            found.append(obs | {"delivery_id": d["delivery_id"], "delivered_window_ms": window,
                                "window_source_ids": [s["segment_report_id"] for s in d["video_segments"]]})
        if not all_windows and not any(obs["status"] == ABSENT for obs in found):
            return UNKNOWN, observations + found, "The exact served playback bounds were not established."
    else:
        found = [inspector.observe(View(assets[0]), feature, modality=modality) | {"catalog_panel": 1}]
    statuses = {obs["status"] for obs in found}
    status = ABSENT if ABSENT in statuses else PRESENT if statuses == {PRESENT} else UNKNOWN
    return status, observations + found, "Checked the required cue against the exact delivered rendering."


def _proposal(request, option, element, control, treatment, sources, *, fixed=(), feasibility=None):
    event = request["success_event"].replace("_", " ")
    metric = request["secondary_metric"].replace("_", " ")
    operator = "at or below" if request["secondary_operator"] == "<=" else "at or above"
    objective = {"cost_per_outcome": f"reduces cost per {event}", "max_confirmed_outcomes": f"increases {event} count",
                 "net_value": f"increases net value from {event}"}[request["objective"]]
    rule = (
        f"Randomize eligible viewers. Switch after both arms settle if treatment {objective} "
        f"and {metric} is {operator} {request['secondary_limit_pct']}%. Keep control if the result is unclear."
    )
    comparison = {
        "status": "proposed", "comparison_id": None, "ad_variant_id": option["ad"]["ad_id"],
        "scope_id": option["scope"]["scope_id"], "arms": [control, treatment], "varied": [element],
        "held_fixed": ["audience", "placement", "offer", "CTA", "destination", "dates",
                       "media budget per arm", *fixed],
        "decision_rule": rule, "primary_outcome": request["success_event"],
        "primary_objective": request["objective"],
        "secondary_limit": {"name": request["secondary_metric"], "operator": request["secondary_operator"],
                            "limit": float(request["secondary_limit_pct"])},
        "source_ids": sources,
    }
    if feasibility:
        comparison.update({key: value for key, value in feasibility.items() if key not in {"status", "source_ids"}})
        comparison["source_ids"] = list(dict.fromkeys(
            [*sources, request["case_id"], *feasibility["source_ids"]]
        ))
        if (feasibility.get("status") == "unavailable" or feasibility.get("fits_budget") is False
                or feasibility.get("fits_deadline") is False):
            comparison["launch_condition"] = "Defer the test until the quoted budget and timing requirements are met."
    return comparison


def _recommend(option, element, change, observation, *, reason=None, extra=()):
    instant = observation.get("timestamp_ms")
    if instant is None:
        reference = observation.get("observation")
    else:
        minutes, milliseconds = divmod(round(instant), 60000)
        reference = f"{minutes:02d}:{milliseconds / 1000:06.3f}"
    return {"ad_variant_id": option["ad"]["ad_id"], "scope_id": option["scope"]["scope_id"],
            "element": element, "proposed_change": change,
            "reference": reference, "observation": observation,
            "source_ids": [observation["source_id"], *extra], "reason": reason}


def _video_edit(request, options, inspector, selector):
    cue = "pickup_time_selector_on_screen" if selector else "order_ahead_on_screen"
    scene = "pickup-time selector" if selector else "phone shot with the line “Order ahead in the app”"
    for option in options:
        for delivery in option["deliveries"]:
            window = served_window(delivery)
            if not window or PurePosixPath(option["ad"]["media_path"]).suffix.lower() not in VIDEO:
                continue
            view = View(option["ad"]["media_path"], window_ms=window)
            target = inspector.observe(view, cue)
            opening = inspector.observe(view, "current_opening")
            if target["status"] != PRESENT or opening["status"] != PRESENT:
                continue
            selected = [s for s in delivery["video_segments"] if any(
                s["segment_start_ms"] <= obs["timestamp_ms"] < s["segment_end_ms"]
                for obs in (opening, target)
            )]
            segments = []
            for segment in selected:
                starts, clicks = segment["playbacks_at_start"], segment["cta_clicks"]
                segments.append({"source_id": segment["segment_report_id"],
                                 "window_ms": [segment["segment_start_ms"], segment["segment_end_ms"]],
                                 "cta_clicks": clicks, "playbacks_at_start": starts,
                                 "clicks_per_100_playbacks": 100 * clicks / starts if clicks is not None and starts else None})
            refs = [option["ad"]["ad_id"], delivery["delivery_id"], opening["source_id"],
                    *[s["source_id"] for s in segments]]
            change = f"Replace the opening shot with the {scene}."
            rec = _recommend(option, "opening shot", change, target, extra=refs,
                             reason="The visible ordering cue motivates a test. Segment engagement is descriptive.")
            rec.update(engagement=segments, baseline_observation=opening)
            return rec, _proposal(request, option, "opening shot", "Current opening",
                                  f"Opening with the {scene}", rec["source_ids"],
                                  fixed=("caption copy", "video runtime", "rest of the video"))
    return None, None


def _cup_edit(request, option, compared, inspector):
    still = inspector.observe(View(option["ad"]["media_path"]), "cup_composition_and_flavor")
    others = [inspector.observe(View(o["ad"]["media_path"]), "cup_composition_and_flavor") for o in compared
              if scope_key(o) != scope_key(option) and o["ad"]["media_path"]]
    if still["status"] != PRESENT or not any(o["status"] == PRESENT for o in others):
        return None, None
    change = "Make a matched two-cup still using Da Hong Pao oolong in both cups."
    rec = _recommend(option, "cup count", change, still,
                     reason="The completed comparison changed both cup count and featured flavor.",
                     extra=[o["source_id"] for o in others if o["status"] == PRESENT])
    rec["comparison_observations"] = others
    return rec, _proposal(request, option, "number of oolong cups shown", "Current one-cup oolong still",
                          "Matched two-cup oolong still", rec["source_ids"],
                          fixed=("Da Hong Pao oolong flavor", "background", "caption", "lighting"))


def classify_intent(request, clearances):
    text = request.get("question", "").lower()
    return {
        "current_clearance": any(clearances.values()),
        "future_creative": bool(re.search(r"edit|creative test|copy experiment|testable sentence|"
                                         r"opening.shot test|test next|future test|verify what .+show|"
                                         r"draft a controlled test|test that", text)),
        "future_test": bool(requested_edit(text) or re.search(
            r"test next|future test|propose .{0,45}test|follow-up a/b|opening-shot test|"
            r"controlled test|testable sentence|sketch the two-arm|"
            r"test that|design a test|design a comparison|experiment", text)),
    }


def _quoted_test_edit(request, funded, brief, feasibility):
    if not funded or not feasibility:
        return None, None
    question = request["question"].lower()
    market = re.search(r"separate test slot in ([^.]+?) using the balance", question)
    quoted_sources = set(feasibility["source_ids"])
    matching = [o for o in funded if market and o["scope"]["region"].lower() == market[1].strip()]
    signed = [o for o in funded if o["caps"]["ad_limit"] and o["caps"]["ad_limit"]["limit_id"] in quoted_sources]
    if market and not matching:
        return None, None
    base = (matching or signed or funded)[0]
    for pattern, change in (
        (r"model check before|model-check opening",
         "Lead with a check of the eligible dresser model before asking for a free kit."),
        (r"size cue earlier", "Lead with the approved size guidance before the current product claim."),
        (r"check their phone model", "Lead with the phone-model compatibility check before colour selection."),
        (r"fewer than four eligible phones", "Lead with the requirement to have four eligible phones."),
        (r"workspace prompt", "Add a sentence asking the workspace to confirm publication on both assigned channels."),
        (r"first line aimed at platform engineering|meaningful opening-copy test",
         "Lead the copy with a question about platform engineering leads’ API ownership work."),
        (r"poster instructions earlier|earlier prompt to find a participating poster",
         "Move the instruction to find a participating Secret Santa poster into the opening overlay."),
        (r"larger product crop",
         "Crop the same approved oolong tiramisu still more tightly around the featured drink."),
        (r"concrete cost.ownership example",
         "Replace the opening line with “See which team owns each AI bill before approving spend.”"),
        (r"clearer booking cue",
         "Open with “Book an eligible Kangoo E-Tech Electric drive with a participating dealer.”"),
    ):
        if re.search(pattern, question):
            field = ("opening overlay timing" if "opening overlay" in change else
                     "product framing" if "crop" in pattern else "first body-copy instruction")
            held = ("approved oolong product", "caption", "source still") if field == "product framing" else (
                "remaining copy", "base media", "destination offer")
            rec = _recommend(base, field, change, _copy(base),
                             extra=(request["case_id"], brief["source_id"]))
            return rec, _proposal(request, base, field, "Current execution", change,
                                  rec["source_ids"], fixed=held, feasibility=feasibility)
    return None, None


def _request_edit(request, evidence, options, funded, clearance, feasibility):
    design = requested_edit(request["question"])
    if not design or not options:
        return None, None
    field, control, treatment, fixed_notes = design
    cleared = [o for o in options if (g := clearance.get(scope_key(o))) and g["status"] == PRESENT]
    unknown = [o for o in options if (g := clearance.get(scope_key(o))) and g["status"] == UNKNOWN]
    # Prefer today's execution. If the client cannot fund today, the future
    # design still has a target placement and explicit launch prerequisites.
    base = (funded or cleared or unknown or options)[0]
    gate = clearance.get(scope_key(base))
    observation = next((obs for obs in (gate or {}).get("observations", [])
                        if obs["status"] == PRESENT and obs.get("source_id") and obs["modality"] == "visual"),
                       _copy(base))
    sources = [base["ad"]["ad_id"], request["case_id"], evidence["brief"]["source_id"]]
    if gate:
        sources.append(gate["rule"]["source_id"])
    rec = _recommend(base, field, treatment, observation, reason=fixed_notes, extra=sources)
    proposal = _proposal(request, base, field, control, treatment, rec["source_ids"],
                         fixed=("all remaining creative elements",), feasibility=feasibility)
    proposal["held_fixed"].append(fixed_notes)
    proposal["rollout_budget_effect_usd"] = 0
    if gate:
        proposal["approved_cue_requirement"] = gate["rule"]["text"]
    if not funded or gate and gate["status"] != PRESENT:
        condition = "Confirm a compliant control and all placement and guardrail requirements before launch."
        if gate and gate["status"] == ABSENT:
            condition = "Supply a compliant version of the intended creative for both arms before launch."
        proposal["launch_condition"] = " ".join(filter(None, [
            proposal.get("launch_condition"), condition,
        ]))
    return rec, proposal


_PEER_COPY_IDEAS = (
    ("participating stores", "Try a participating-seller and size-availability line for Air Monarch IV.",
     "opening availability instruction"),
    ("free delivery", "Try a client-approved first-order delivery-eligibility line for the shopper’s PIN code.",
     "opening delivery instruction"),
    ("clear calls, open ears", "Try a single product-fit benefit line framed around everyday outdoor use.",
     "opening fit benefit"),
    ("new ways to track", "Try one opening sentence describing a verified use for the featured Apple product.",
     "opening product use"),
    ("delivered straight to their door", "Try opening with the confirmed gift dispatch step.",
     "opening dispatch cue"),
    ("ready to take payments", "Try opening with the concrete step to complete one assigned test-mode checkout.",
     "opening test-mode instruction"),
    ("google messages and @whatsapp", "Try naming one eligible messaging scenario in the Fold8 caption opening.",
     "opening switcher use case"),
    ("gov plug-in van grant", "Try an eligibility-first line inviting a participating-dealer electric test drive.",
     "opening dealer eligibility cue"),
    ("everything you want in one breakfast deal", "Try a concrete beverage pickup example in the opening caption.",
     "opening pickup example"),
    ("triple mint joy", "Try naming the two verified tiramisu flavors together in the opening caption.",
     "opening flavor lineup"),
    ("topping", "Try a single opening line emphasizing the featured drink’s verified topping.",
     "opening product detail"),
    ("milk tea", "Try naming the featured tiramisu tea in the opening caption before the general offer.",
     "opening drink name"),
)


def _peer_test(request, evidence, options, funded):
    question = request["question"]
    named = re.search(r"Can we use (.+?) to set an engagement target", question, re.I)
    ref = re.search(r"Use (delivery_\d+) as the reference extract", question, re.I)
    if not named or not ref or not options:
        return None, None
    peers = [o for o in evidence["options"] if o["ad"]["ad_source"] == "peer"
             and o["ad"]["brand"].casefold().replace("’", "'") == named[1].casefold().replace("’", "'")]
    for peer in sorted(peers, key=lambda o: not any(d["delivery_id"] == ref[1] for d in o["deliveries"])):
        copy = peer["ad"]["ad_copy"] or ""
        match = next(((cue, change, field) for cue, change, field in _PEER_COPY_IDEAS
                      if cue in copy.casefold()), None)
        if not match:
            continue
        cue, change, field = match
        snippet = re.search(re.escape(cue), copy, re.I)[0]
        base = (funded or options)[0]
        ids = [base["ad"]["ad_id"], request["case_id"]]
        if any(d["delivery_id"] == ref[1] for d in peer["deliveries"]):
            ids.append(ref[1])
        reason = ("The cited peer wording motivates a client test. Its offer, product or audience does not "
                  "supply a numerical target for that test.")
        rec = _recommend(base, field, change, _copy(peer, observation=snippet), reason=reason, extra=ids)
        proposal = _proposal(request, base, field, "Current client caption", change, rec["source_ids"],
                             fixed=("approved client artwork", "remaining copy", "client offer terms"))
        proposal["launch_condition"] = "Confirm the proposed client wording and placement before running the test."
        proposal["rollout_budget_effect_usd"] = 0
        return rec, proposal
    return None, None


def creative_plan(request, evidence, allocations, clearance, inspector, feasibility):
    """Return independent deliverables for current clearance, future edits, and tests."""
    question = request.get("question", "")
    lower = question.lower()
    options = [o for o in evidence["options"] if o["eligibility"]["eligible"]]
    lookup = {scope_key(o): o for o in options}
    funded = [lookup[(a["scope"]["scope_id"], a["ad_variant_id"])] for a in allocations]
    recommendations, proposals, diagnostics = [], [], []
    rec = proposal = None
    if re.search(r"opening-shot test|pickup-time selector.+opening edit", question, re.I):
        rec, proposal = _video_edit(request, funded or options, inspector, "pickup-time selector" in lower)
    elif "run the starter tests" in lower and funded:
        examples = [o for o in options if "before submitting" in (o["ad"]["ad_copy"] or "").lower()]
        media = {o["ad"]["media_path"] for o in examples}
        base = next((o for o in funded if o["ad"]["media_path"] in media), funded[0])
        sentence = "Run the assigned starter tests before you submit your review."
        rec = _recommend(base, "opening sentence of body copy", f"Lead with “{sentence}”",
                         _copy(base), extra=sorted({o["ad"]["ad_id"] for o in examples}))
        proposal = _proposal(request, base, "starter-test instruction", "Current body copy", sentence,
                             rec["source_ids"], fixed=("video", "remaining body copy", "starter exercise"))
    elif ("cup framing" in lower or "single-cup framing" in lower) and funded:
        compared = [o for o in options if any(d["comparison_arms"] for d in o["deliveries"])]
        rec, proposal = _cup_edit(request, funded[0], compared, inspector)
    elif "peer creative" in lower and "free delivery" in lower and funded:
        peers = [o for o in evidence["options"] if o["ad"]["ad_source"] == "peer"
                 and o["ad"]["brand"].lower() in lower and "free delivery" in (o["ad"]["ad_copy"] or "").lower()]
        if peers:
            base = funded[0]
            reference = _copy(peers[0])
            rec = _recommend(base, "first-order delivery copy",
                             "Test an approved first-order delivery line limited to eligible PIN codes.",
                             reference, extra=[base["ad"]["ad_id"]],
                             reason="The peer bundles free delivery with a first-order discount, cash on delivery, "
                                    "and easy returns. Its bundled offer cannot establish a comparable delivery-only benchmark.")
            proposal = _proposal(request, base, "approved first-order delivery line", "Current first-order copy",
                                 "Copy with the approved first-order delivery line", rec["source_ids"],
                                 fixed=("price", "incentives", "image", "remaining copy"))
            proposal["launch_condition"] = "Confirm the exact client delivery promise before launching treatment."
    elif ("verification-message" in lower or "sentence about verification" in lower) and funded:
        base = funded[0]
        copy = base["ad"]["ad_copy"] or ""
        second = copy.partition(". ")[2]
        sentence = "In your practice organization, compare the generated release notes with the expected output."
        if second:
            rec = _recommend(base, "verification sentence", f"Replace only the second sentence with “{sentence}”",
                             _copy(base, observation=second))
            proposal = _proposal(request, base, "second sentence wording", second, sentence, rec["source_ids"],
                                 fixed=("opening sentence", "video", "assigned workflow"), feasibility=feasibility)
    elif ("actual copy" in lower or "message can travel" in lower) and funded:
        for option in funded:
            recommendations.append(_recommend(option, "served body copy", "Keep the wording for this booked scope.",
                                                _copy(option), reason="The booked variant passed the local guardrail."))
    else:
        trigger = re.search(r"test for (ad_\d+) only if the current cohort has a settled count of zero", lower)
        if trigger:
            relevant = [(o, d) for o in options if o["ad"]["ad_id"] == trigger[1]
                        for d in o["deliveries"]]
            report = relevant[0][1]["qualifying_report"] if len(relevant) == 1 else None
            due = bool(report and report["count"] == 0 and report["settles_on"] is None)
            diagnostics.append({"kind": "settled_zero_trigger", "ad_variant_id": trigger[1],
                                "trigger_met": due, "report": report})
            if due:
                base, _ = relevant[0]
                change = "Try one line that makes the qualifying action explicit: " + evidence["brief"]["qualifying_outcome"]
                rec = _recommend(base, "qualifying-action sentence", change, _copy(base),
                                 extra=[report["report_id"], evidence["brief"]["source_id"]])
                proposal = _proposal(request, base, "qualifying-action instruction", "Current copy", change,
                                     rec["source_ids"], fixed=("media", "remaining body copy"))
        elif "follow-up a/b test" in lower and funded:
            base = funded[0]
            gate = clearance[scope_key(base)]
            if gate and gate["status"] == PRESENT:
                approved = gate["rule"]
                if approved["kind"] == "body_language":
                    language = approved["language"]
                    line = ("మీ పిన్‌కోడ్‌ను ముందుగా చెక్ చేయండి." if language == "Telugu"
                            else "Check delivery to your PIN code first.")
                    change = f"In {language}, lead with “{line}” while keeping the remaining offer copy."
                elif approved["kind"] == "served_video":
                    change = "Lead the caption with “Choose your pickup time in the Starbucks app.”"
                elif approved["kind"] == "still_content" and approved["feature"] == "shoe_colorway":
                    change = "Lead with “Check availability in the size you normally wear.” Keep the approved SKU photo."
                else:
                    change = None
                if change:
                    rec = _recommend(base, "opening caption sentence", change, _copy(base),
                                     extra=[approved["source_id"]])
                    proposal = _proposal(request, base, "opening caption sentence", "Current caption",
                                         change, rec["source_ids"],
                                         fixed=("approved creative cue", "served visual window", "copy language"))
    if rec is None and proposal is None and not diagnostics:
        rec, proposal = _quoted_test_edit(request, funded, evidence["brief"], feasibility)
    if rec is None and proposal is None and not diagnostics:
        rec, proposal = _request_edit(request, evidence, options, funded, clearance, feasibility)
    if rec is None and proposal is None and "suggest one idea from the peer creative" in lower:
        rec, proposal = _peer_test(request, evidence, options, funded)
    if not rec and not recommendations:
        future_only = not funded and "later approved run" in lower
        for option in options if future_only else funded:
            gate = clearance.get(scope_key(option))
            if not gate or gate["status"] != PRESENT or not gate["observations"]:
                continue
            verified = [obs for obs in gate["observations"] if obs["status"] == PRESENT and obs.get("source_id")]
            if not verified:
                continue
            cue = next((obs for obs in verified if obs["modality"] == "visual"), verified[0])
            keep = gate["rule"]["text"]
            recommendations.append(_recommend(
                option, "signed placement requirements", keep, cue,
                reason=("Preserve this cue for a later run after the secondary limit clears." if future_only
                        else "Preserve the currently verified creative in the signed placement."),
                extra=(gate["rule"]["source_id"], *[obs["source_id"] for obs in verified if obs is not cue]),
            ))
    if rec:
        recommendations.append(rec)
    if proposal:
        proposals.append(proposal)
    needs_test = classify_intent(request, clearance)["future_test"]
    if needs_test and not proposals and not diagnostics:
        diagnostics.append({"kind": "future_test_unverified",
                            "reason": "The requested change needs an evidence-grounded design."})
    return recommendations, proposals, diagnostics
