"""hoi_gen phases -> ARCTIC-style segments: one verb, the object and the hands ("Open the laptop using both hands.").

hoi_gen labels every frame with each hand's phase, "left:hold:l_base|right:articulate:r_lid:lid_hinge", and its spec
describes each phase in a free-form note ("swing the lid shut"). The verb follows from the phase type:

    reach       grasp
    move        lift / place, from the object's height; other moves have no ARCTIC verb and are dropped
    articulate  see articulate_verb. As ARCTIC's annotators do, a scissors' closing stroke and the reopening after it
                are one "cut", and a burst of key presses is one "type"
    hold, release   nothing
"""
import re

import numpy as np

HANDS = ("left", "right")
MIN_FRAMES = 10       # ARCTIC's 5% shortest segments have 16 frames or less
MIN_LIFT = 0.02       # m
MAX_GAP = 20          # frames between the strokes of one "cut" or the presses of one "type"
ATTACHED = 2          # hand_state: 0 free, 1 approaching, 2 attached, 3 releasing

KEYBOARDS = ("keyboard", "laptop", "typewriter", "calculator", "phone", "piano")
OPENABLE = {"hinge_open", "drawer_slide", "fold"}
AWAY = re.compile(r"\b(re)?(open|opens|opening|unfold|unfolds|unlatch|spread|spreads|apart)\b")
BACK = re.compile(r"\b(close|closes|closing|closed|shut|shuts|fold|folds|folding|together)\b")
LID = re.compile(r"\b(lid|cap|cover|hood)\b")
LID_UP = re.compile(r"\b(lift|lifts|raise|raises|up|off)\b")
LID_DOWN = re.compile(r"\b(lower|lowers|down|onto)\b")
RETURN = re.compile(r"\b(springs?|spring|pops?|let|lets|release|releases|returns?|rises?|ease|come|comes)\b")
PRESS = re.compile(r"\b(press|presses|tap|taps|click|clicks|button|key|spacebar|push)\b")
# First match wins. Words that only say where a part goes (swing, tilt, raise, slide, ...) are "adjust"
WORDS = [
    ("squeeze", r"squeeze|squeezes|pinch|clamp|crack"),
    ("press", r"press|presses|tap|taps|click|clicks|pump|plunge"),
    ("twist", r"twist|twists|screw|unscrew|tighten|loosen"),
    ("spin", r"spin|spins|crank|cranks|wind|winds|roll|rolls|whirl|twirl"),
    ("turn", r"turn|turns|rotate|rotates|swivel|swivels|dial"),
    ("flip", r"flip|flips|flick|flicks|switch|toggle"),
    ("pull", r"pull|pulls|draw|draws|drag"),
    ("push", r"push|pushes|nudge"),
]
WORDS = [(verb, re.compile(rf"\b({words})\b")) for verb, words in WORDS]


def note_direction(note):
    """+1 opens, -1 closes, 0 unclear."""
    away, back = bool(AWAY.search(note)), bool(BACK.search(note))
    if away == back and LID.search(note):
        away, back = bool(LID_UP.search(note)), bool(LID_DOWN.search(note))
    return 0 if away == back else (1 if away else -1)


def runs(labels):
    """[(start, end, label)] of the maximal runs of equal labels, None skipped."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if labels[start] is not None:
                out.append((start, i, labels[start]))
            start = i
    return out


def phase_runs(phase, spec_phases, fps):
    """One dict per phase of each hand: hand, type, joint, start, end (frames) and the spec's note."""
    out = []
    for hand in HANDS:
        labels = []
        for label in phase:
            parts = [p.split(":") for p in str(label).split("|") if p.startswith(hand + ":")]
            labels.append((parts[0][1], parts[0][3] if len(parts[0]) > 3 else "", parts[0][2]) if parts else None)
        for start, end, (kind, joint, _) in runs(labels):
            overlap = [(min(p["t"][1] * fps, end) - max(p["t"][0] * fps, start), str(p.get("note") or ""))
                       for p in spec_phases if p.get("hand") == hand and p.get("type") == kind]
            note = max(overlap)[1] if overlap and max(overlap)[0] > 0 else ""
            out.append(dict(hand=hand, kind=kind, joint=joint, start=start, end=end, note=note.lower()))
    return out


def joint_directions(events):
    """joint -> sign of the qpos change that opens it, from the joint's events whose notes say it."""
    votes = {}
    for ev in events:
        votes[ev["joint"]] = votes.get(ev["joint"], 0) + note_direction(ev["note"]) * np.sign(ev["dq"])
    return {j: np.sign(v) for j, v in votes.items() if v != 0}


def articulate_verb(ev, name, interactions, slider, directions):
    """(verb, rule) of one articulate event; verb None = no segment.

    ev: note, joint, dq (qpos change), returns (the joint moves back towards its first value)
    directions: joint_directions of the clip. They agree with 99% of the notes that say the direction themselves;
        whether the part ends nearer to the rest of the object was tried too, and mislabels laptops
    """
    note, travel = ev["note"], abs(ev["dq"])
    if ev["returns"] and re.search(r"\b(let|lets|springs?)\b", note):
        return None, "spring back"
    # Buttons and keys travel millimeters. Their way back up is no action
    if (slider and travel < 0.012 and ("press_button" in interactions or PRESS.search(note))):
        if RETURN.search(note) or ev["returns"]:
            return None, "spring back"
        return ("type" if any(k in name for k in KEYBOARDS) else "press"), "button"

    # Every open / close / fold word counts, except for faucets and valves, where the water opens
    openable = bool(OPENABLE & set(interactions)) or "scissors" in name
    says = note_direction(note) if openable or not re.search(r"\b(water|valve|tap|flow)\b", note) else 0
    if says:
        return ("open" if says > 0 else "close"), "note"
    if slider and "drawer_slide" in interactions:
        out, into = bool(re.search(r"\bout\b", note)), bool(re.search(r"\b(in|into|inside)\b", note))
        if out != into:
            return ("open" if out else "close"), "drawer"
    if "scissors" in name and re.search(r"\b(snip|snips|cut|cuts|squeeze)\b", note):
        return "close", "note"
    for verb, words in WORDS:
        # "turn the lid", "pull the drawer", "push it back in" are still opening and closing
        if words.search(note) and not (openable and verb in ("turn", "flip", "pull", "push") and
                                       ev["joint"] in directions):
            return verb, "word"
    if openable:
        if ev["joint"] in directions:
            return ("open" if directions[ev["joint"]] * ev["dq"] > 0 else "close"), "same joint"
    return "adjust", "other"


def merge_strokes(events, name):
    """'close' + 'open' of scissors -> 'cut'; bursts of 'type' -> one 'type'."""
    out = []
    for ev in sorted(events, key=lambda e: e["start"]):
        last = out[-1] if out else None
        near = last is not None and ev["start"] - last["end"] <= MAX_GAP and ev["acting"] == last["acting"]
        if "scissors" in name and ev["verb"] == "close":
            ev = dict(ev, verb="cut")
        elif "scissors" in name and ev["verb"] == "open" and near and last["verb"] == "cut" and not last.get("done"):
            out[-1] = dict(last, end=ev["end"], done=True)
            continue
        elif ev["verb"] == "type" and near and last["verb"] == "type":
            out[-1] = dict(last, end=ev["end"])
            continue
        out.append(ev)
    return out


def merge_hands(events):
    """The same verb by both hands at the same time (IoU of half or more) is one event of both hands."""
    out = []
    for ev in sorted(events, key=lambda e: (e["start"], e["end"])):
        for i, other in enumerate(out):
            inter = min(ev["end"], other["end"]) - max(ev["start"], other["start"])
            union = max(ev["end"], other["end"]) - min(ev["start"], other["start"])
            if ev["verb"] == other["verb"] and ev["acting"] != other["acting"] and 2 * inter >= union:
                out[i] = dict(other, start=min(ev["start"], other["start"]), end=max(ev["end"], other["end"]),
                              acting=HANDS)
                break
        else:
            out.append(ev)
    return out


def sides(acting, hand_state, start, end):
    """ARCTIC lists a segment once per wording that fits: both / left / right."""
    if len(acting) == 2:
        return ["both", "left", "right"]
    other = 1 - HANDS.index(acting[0])
    holds = (hand_state[start:end, other] == ATTACHED).mean() >= 0.5
    return ["both", acting[0]] if holds else [acting[0]]


def clip_segments(phase, hand_state, spec_phases, name, interactions, qpos, sliders, height, fps=30):
    """All segments of a clip.

    Args:
        name, interactions: the object's catalog name and joint interactions
        qpos: joint -> [T]; sliders: names of the prismatic joints; height: [T] height of the object in meters
    Returns:
        [dict(verb, sides, start, end, rule, note, joint)], end exclusive
    """
    events = [r for r in phase_runs(phase, spec_phases, fps) if r["kind"] in ("reach", "move", "articulate")]
    for ev in events:
        if ev["kind"] == "articulate":
            q = qpos[ev["joint"]]
            ev["dq"] = q[ev["end"] - 1] - q[ev["start"]]
            # A press travels away from the joint's first value, its way back up returns to it
            ev["returns"] = abs(q[ev["end"] - 1] - q[0]) < abs(q[ev["start"]] - q[0])
    directions = joint_directions([ev for ev in events if ev["kind"] == "articulate"])

    labelled = []
    for ev in events:
        if ev["kind"] == "reach":
            verb, rule = "grasp", "reach"
        elif ev["kind"] == "move":
            dz = height[ev["end"] - 1] - height[ev["start"]]
            verb, rule = ("lift" if dz > 0 else "place") if abs(dz) >= MIN_LIFT else None, "height"
        elif ev["dq"] == 0:
            verb, rule = None, "still"
        else:
            verb, rule = articulate_verb(ev, name, interactions, ev["joint"] in sliders, directions)
        if verb:
            labelled.append(dict(verb=verb, rule=rule, start=ev["start"], end=ev["end"], acting=(ev["hand"],),
                                 note=ev["note"], joint=ev["joint"]))

    per_hand = [merge_strokes([ev for ev in labelled if ev["acting"] == (hand,)], name) for hand in HANDS]
    return [dict(ev, sides=sides(ev["acting"], hand_state, ev["start"], ev["end"]))
            for ev in merge_hands(per_hand[0] + per_hand[1]) if ev["end"] - ev["start"] >= MIN_FRAMES]
