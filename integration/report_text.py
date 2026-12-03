"""Evidence-linked English mention rules for the 25 labels in the project CSV.

Only the narrative, findings, and impression are interpreted. A missing match
is not a negative clinical finding. Mixed explicit statements may describe
different sides; the returned quotations retain those distinctions for review.
"""

import re


_RULES = {
    "lbl_spine_degen": ("Spinal degeneration", "تغيّرات تنكسية بالعمود الفقري",
        r"spondylosis|spondylotic changes|(?:thoracic|spinal|vertebral|thoracolumbar|t[- ]spine) (?:osteophytes?|degenerati(?:on|ve changes?))|degenerative (?:disc disease|changes?) (?:in|of|throughout|involving) (?:the )?(?:thoracic |visualized |lower |cervical |lumbar |thoracolumbar ){0,3}(?:spine|vertebr(?:ae|al bodies))|degenerative (?:thoracic |spinal )?(?:spondylosis|disc disease)"),
    "lbl_airspace_opacity": ("Airspace opacity", "عتامة رئوية",
        r"(?:air\s?space|alveolar|parenchymal|pulmonary|lung|bibasilar|basilar|perihilar|interstitial|patchy|streaky|focal) (?:(?:air\s?space|lung|alveolar|parenchymal) )?(?:opacit(?:y|ies)|disease|infiltrates?|consolidations?)|(?:opacit(?:y|ies)|infiltrates?) (?:within|in|at|overlying) (?:the )?(?:(?:right|left|upper|middle|lower|bilateral|both) ){0,4}(?:lung|lobes?|bases?|apex|apices)|(?:air\s?space )?consolidations?|(?:focal |pulmonary )?infiltrates?"),
    "lbl_granuloma": ("Granuloma", "ورم حبيبي أو آثار مرض حبيبي",
        r"granulom(?:a|as|ata)|granulomatous (?:disease|infection|changes?|sequelae)"),
    "lbl_atelectasis": ("Atelectasis", "انخماص رئوي",
        r"atelectas(?:is|es)|atelectatic (?:changes?|opacit(?:y|ies)|bands?)|(?:right|left) (?:upper|middle|lower) lob(?:e|ar) collapse|lobar collapse"),
    "lbl_low_lung_volumes": ("Low lung volumes", "انخفاض حجم الرئتين",
        r"(?:low|decreased|reduced|small) (?:lung |pulmonary )volumes?|hypoinflat(?:ed|ion)|underinfl(?:ation|ated)|poor inspirat(?:ion|ory (?:effort|volume))"),
    "lbl_hyperinflation": ("Hyperinflation", "فرط انتفاخ الرئتين",
        r"hyper[- ]?inflat(?:ed|ion)|hyper[- ]?expan(?:ded|sion)|increased lung volumes?"),
    "lbl_cardiomegaly": ("Cardiomegaly", "تضخّم القلب",
        r"cardiomegaly|(?:enlargement of (?:the )?|enlarged )(?:cardiac silhouette|cardiomediastinal silhouette|heart(?: size)?)|(?:cardiac silhouette|cardiomediastinal silhouette|heart(?: size)?|cardiac size) (?:(?:is|appears|remains|again|mildly|mildly to moderately|moderately|slightly|markedly|grossly) ){0,4}enlarged|cardiac enlargement|normal (?:heart|cardiac) size|(?:heart size|cardiac size|cardiac silhouette) (?:is |remains |appears )?(?:within normal (?:size )?limits|normal(?: in size)?)"),
    "lbl_pulmonary_scarring": ("Pulmonary scarring", "تندّب رئوي",
        r"(?:pulmonary|parenchymal|pleuroparenchymal|lung|apical|biapical|bibasilar|basilar) scarr?ing|(?:pulmonary|parenchymal|apical|basilar) scars?|scarring (?:of|within|in|at) (?:both |the )?(?:(?:right|left|upper|middle|lower|bilateral) ){0,3}(?:lung|lobes?|apex|apices|bases?)"),
    "lbl_surgical_hardware": ("Surgical hardware", "أدوات أو مثبّتات جراحية",
        r"(?:median )?sternotomy (?:wires?|sutures?)|(?:surgical|cholecystectomy|mediastinal|axillary) clips?|(?:spinal |orthop(?:a?e)dic |fixation )hardware|(?:fusion|fixation) (?:plates?|rods?|screws?)"),
    "lbl_fracture": ("Fracture", "كسر عظمي", r"fractures?|fractured (?:ribs?|clavicle|vertebra)"),
    "lbl_pleural_effusion": ("Pleural effusion", "انصباب جنبي",
        r"(?:pleural )?effusions?|pleural fluid(?: collections?)?|hydrothorax"),
    "lbl_pulmonary_nodule": ("Pulmonary nodule", "عقدة رئوية",
        r"(?:pulmonary|lung|subpleural|parenchymal|lobe|basilar|apical|midlung) nodul(?:es?|ar densit(?:y|ies))|nodul(?:es?|ar densit(?:y|ies)) (?:within|in|at|overlying|over) (?:the )?(?:(?:right|left|upper|middle|lower|both|bilateral) ){0,4}(?:lung|lobes?|bases?|apex|apices)"),
    "lbl_emphysema": ("Emphysema", "نفاخ رئوي",
        r"emphysema|emphysematous (?:lungs?|lung disease|changes?|bullae|hyperinflation)"),
    "lbl_critical_devices": ("Support devices and lines", "أجهزة دعم وأنابيب وقساطر",
        r"(?:endotracheal|tracheostomy|nasogastric|enteric|feeding|chest) tubes?|(?:central (?:venous )?|venous |dialysis |subclavian |jugular |picc )catheters?|(?:central (?:venous )?|picc )lines?|picc|pacemakers?|(?:implantable (?:cardioverter )?)?defibrillators?|port[- ]a[- ]cath"),
    "lbl_lymph_node_calcification": ("Lymph node calcification", "تكلّس عُقد ليمفاوية",
        r"calcified (?:(?:right|left|bilateral|mediastinal|hilar|and) ){0,5}lymph (?:nodes?|\[unk\])|(?:hilar|mediastinal) (?:nodal |lymph node )calcifications?|(?:lymph node|nodal) calcifications?"),
    "lbl_aortic_calcification": ("Aortic calcification", "تكلّس الأورطي",
        r"(?:aortic (?:arch |wall )?|aortic atherosclerotic )calcifications?|(?:atherosclerotic )?calcifications? (?:of|in|within|along) (?:the )?(?:thoracic |descending |ascending |abdominal )?aort(?:a|ic arch)|calcified (?:thoracic )?aort(?:a|ic arch)|(?:thoracic )?aorta (?:is |appears )?calcified"),
    "lbl_pulmonary_edema": ("Pulmonary edema", "وذمة رئوية",
        r"(?:pulmonary|interstitial|alveolar|cardiogenic|lung) (?:o?edema)|(?:pulmonary )?oedematous lungs?"),
    "lbl_diaphragm_elevation": ("Elevated diaphragm", "ارتفاع الحجاب الحاجز",
        r"(?:elevation|eventration) of (?:the )?(?:(?:right|left|both) )?(?:hemi)?diaphragms?|elevated (?:right |left |bilateral )?(?:hemi)?diaphragms?|(?:hemi)?diaphragm (?:is |remains |appears )?(?:slightly |mildly )?elevated|(?:right|left) (?:hemi)?diaphragm elevation"),
    "lbl_hiatal_hernia": ("Hiatal hernia", "فتق حجابي", r"hiat(?:al|us) hernias?|paraesophageal hernias?"),
    "lbl_copd_features": ("COPD features", "علامات مرض الانسداد الرئوي المزمن",
        r"copd|chronic obstructive (?:pulmonary|lung|airway) disease"),
    "lbl_pulmonary_congestion": ("Pulmonary congestion", "احتقان رئوي",
        r"(?:pulmonary (?:venous |vascular )?|vascular |central vascular )congestion|pulmonary venous hypertension|cephalization of (?:the )?pulmonary (?:vessels|vasculature)"),
    "lbl_pulmonary_fibrosis": ("Pulmonary fibrosis", "تليّف رئوي",
        r"(?:pulmonary|interstitial|lung|parenchymal) fibrosis|(?:interstitial |pulmonary )fibrotic changes?|fibrotic (?:lung disease|changes? (?:in|of) (?:both |the )?lungs?)"),
    "lbl_lung_mass": ("Lung mass", "كتلة رئوية",
        r"(?:lung|pulmonary|parenchymal|lobe|basilar|apical) mass(?:es)?|mass(?:es)? (?:within|in|at|overlying) (?:the )?(?:(?:right|left|upper|middle|lower|both|bilateral) ){0,4}(?:lung|lobes?|bases?|apex|apices)"),
    "lbl_pleural_thickening": ("Pleural thickening", "سماكة الغشاء الجنبي",
        r"pleural thicken(?:ing|ings)|thickened pleura"),
    "lbl_pneumothorax": ("Pneumothorax", "استرواح الصدر",
        r"pneumothora(?:x|ces)|pleural air collections?"),
}

LABELS = {key: {"en": en, "ar": ar} for key, (en, ar, _) in _RULES.items()}
_PATTERNS = {key: re.compile(rf"\b(?:{pattern})(?!\w)", re.I) for key, (_, _, pattern) in _RULES.items()}

_HEADING = re.compile(
    r"(?im)\b(?P<name>clinical (?:history|indication|information)|history|indications?|"
    r"reasons? for (?:exam|study)|comparison|technique|recommendations?|findings|"
    r"impressions?|conclusions?|observations|report)\s*(?::|(?=[ \t]*$))"
)
_ACTIVE_SECTIONS = {"findings", "impression", "impressions", "conclusion", "conclusions", "observations", "report"}
_SENTENCE_END = re.compile(r"(?<!\d)\.(?=\s|$|[A-Z])|(?<!\d)\.(?=[a-z])|(?<=\d)\.(?!\d)|[;!?]|\n[ \t]*\n")
_CLAUSE_END = re.compile(
    r"\b(?:but|however|whereas|although|yet|except for)\b|"
    r"(?:,\s*|\band\s+)(?=(?:(?:there|this|it) (?:is|are|may)|(?:the )?(?:heart|lungs?) (?:is|are)))|"
    r"\bwith (?=(?:new|residual|persistent)\b)", re.I
)
_STABLE = re.compile(
    r"\b(?:no|without) (?:evidence of )?(?:significant |appreciable |definite )?(?:interval )?"
    r"(?:change|increase|decrease|worsening|progression|improvement) (?:in|of)\b", re.I
)
_CUE = re.compile(
    r"(?P<uncertain>\b(?:cannot|can not|can't|could not|unable to|difficult to) (?:entirely |completely )?(?:exclude|rule out)|"
    r"\b(?:may|might|could|possible|possibly|probable|probably|likely|question(?:able)?|suspect(?:ed)?|"
    r"suggest(?:s|ing|ive of)?|suspicious for|concerning for|concern for|equivocal|uncertain|unlikely|differential (?:includes|considerations)|versus|vs\.?)\b|"
    r"\bno (?:definite|convincing|clear|large|significant|new|worsening|increasing)\b)|"
    r"(?P<negated>\b(?:no (?:findings?|evidence) (?:to suggest|suggestive of|suspicious for)|not suggestive of|"
    r"no|without|negative for|free (?:of|from)|absence of|clear of|lacks?|neither|no longer|resolution of|resolved|interval removal of)\b)|"
    r"(?P<history>\b(?:history of|prior history of|evaluate for|rule out|assess for|follow[- ]up (?:of|for)|"
    r"(?:resection|surgery|treatment) (?:of|for)|previously (?:seen|noted|demonstrated|present)|"
    r"(?:prior|previous) (?:study|exam(?:ination)?|film|ct|radiograph) (?:showed|showing|demonstrat(?:ed|ing)|revealed|with)|"
    r"seen (?:on|only on) (?:the )?(?:prior|previous) (?:study|examination|ct|film))\b)",
    re.I,
)
_PREDICATE = re.compile(
    r"\b(?:is|are|were|was|remains?|appear[s]?) (?:(?:again|not|now|also|still|clearly|likely) )*"
    r"(?:seen|present|identified|noted|visualized|demonstrated|evident|absent|excluded|resolved)|"
    r"\b(?:has|have) (?:completely )?resolved\b", re.I
)
_LINK = re.compile(r"\s*(?:,|/|(?:,\s*)?\b(?:and|or|nor)\b)[\s,]*(?:(?:an?|any|small|large|right|left|bilateral|focal|new)\s+)*", re.I)
_AFTER_UNCERTAIN = re.compile(
    r"^\W*(?:(?:is|are) )?(?:not (?:entirely |completely )?(?:excluded|ruled out)|"
    r"(?:cannot|can not|can't|could not) be (?:entirely |completely )?(?:excluded|ruled out)|"
    r"not (?:clearly|convincingly|definitely|readily|well) (?:seen|visualized|demonstrated|identified)|"
    r"(?:is |are )?(?:possible|probable|suspected|unlikely)|versus\b|vs\.?\s)", re.I
)
_AFTER_NEG = re.compile(
    r"^\W*(?:(?:seen|noted|demonstrated) previously\s*)?(?:(?:is|are|was|were|has|have|appears?|remains?)\s+)?(?:now |since |completely |also |grossly )*"
    r"(?:not (?:seen|visualized|noted|identified|present|evident|demonstrated)|absent|resolved|"
    r"no longer (?:seen|present|visualized|evident|identified)|been removed)\b", re.I
)
_CURRENT = re.compile(r"^\W*(?:persists?|(?:is|are|remains?|appears?) (?:again |still |also )*"
                      r"(?:present|visible|seen|unchanged|stable|evident|noted|identified|demonstrated))\b", re.I)
_PAST_ONLY = re.compile(r"^\s*(?:(?:was|were) )?(?:(?:seen|noted|demonstrated) )?"
                        r"(?:previously|on (?:the )?(?:prior|previous) (?:film|exam|ct|study|radiograph))\b", re.I)
_OTHER_SITE = re.compile(r"(?:pericardial|joint|abdominal|knee|elbow|hip|subcutaneous|surgical|chest wall|soft tissue)\s+$", re.I)


def _body_sections(text):
    start, active = 0, True
    for heading in _HEADING.finditer(text):
        if active and heading.start() > start:
            yield start, heading.start()
        active = heading.group("name").lower() in _ACTIVE_SECTIONS
        start = heading.end()
    if active:
        yield start, len(text)


def current_report_text(text):
    """Return narrative/findings/impression content, excluding recognized context-only sections."""
    return "\n".join(text[start:end].strip() for start, end in _body_sections(text) if text[start:end].strip())


def _sentences(text):
    for start, stop in _body_sections(text):
        for end in _SENTENCE_END.finditer(text, start, stop):
            # Preserve source offsets, including the sentence's punctuation.
            if start < end.end():
                yield start, end.end()
            start = end.end()
        if start < stop:
            yield start, stop


def _mentions(clause):
    found = []
    for key, pattern in _PATTERNS.items():
        for match in pattern.finditer(clause):
            prefix = clause[:match.start()]
            if key in ("lbl_pleural_effusion", "lbl_emphysema") and _OTHER_SITE.search(prefix):
                continue
            found.append((match.start(), match.end(), key))
    return sorted(found)


def _assertion(clause, matches, index):
    start, end, _ = matches[index]
    # A coordinated list can share a final predicate: "effusion or pneumothorax is absent".
    shared_end = end
    for next_start, next_end, _ in matches[index + 1:]:
        if next_start < shared_end:
            continue
        if not _LINK.fullmatch(clause[shared_end:next_start]):
            break
        shared_end = next_end
    suffix = clause[shared_end:]
    prefix = _PREDICATE.split(_STABLE.sub(" stable ", clause[:start]))[-1]
    cues = list(_CUE.finditer(prefix))
    cue = cues[-1].lastgroup if cues else None
    if _AFTER_UNCERTAIN.search(suffix):
        return "uncertain"
    if _AFTER_NEG.search(suffix):
        return "negated"
    if cue == "history" or _PAST_ONLY.search(suffix):
        # A current observation can explicitly reassert a previously mentioned finding.
        return "affirmed" if _CURRENT.search(suffix) else None
    if cue == "negated" and index:
        # A new clause may have only a comma instead of a contrast conjunction.
        prev_end = matches[index - 1][1]
        gap = clause[prev_end:start]
        if _CURRENT.search(suffix) and (
            re.match(r"\s*(?:,\s*(?:and\s+)?|\band\s+)(?:an?|small|mild|large|moderate|trace)\b", gap, re.I)
            or ("," in gap and not _LINK.fullmatch(gap))
        ):
            return "affirmed"
        if re.match(r"\s*,\s*and\s+(?:small|mild|large|moderate|trace)\b", gap, re.I):
            return "uncertain"
    if cue:
        return cue
    if re.search(r"\b(?:previous|prior) (?:right |left |bilateral )?$", prefix, re.I) and not _CURRENT.search(suffix):
        return None
    if re.search(r"\[unk\]\s+(?:(?:a|an|small|right|left|bilateral)\s+)*$", prefix, re.I) or suffix.strip() == "?":
        return "uncertain"
    return "affirmed"


def extract_report(text):
    """Return per-label status and exact source quotes with half-open character offsets."""
    result = {key: {"status": "not_mentioned", "evidence": []} for key in LABELS}
    for left, right in _sentences(text):
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        sentence = text[left:right]
        for clause in _CLAUSE_END.split(sentence):
            matches = _mentions(clause)
            for i, (start, end, key) in enumerate(matches):
                status = _assertion(clause, matches, i)
                if status is None:
                    continue
                if key == "lbl_cardiomegaly" and "normal" in clause[start:end].lower():
                    status = "negated" if status == "affirmed" else "uncertain"
                quote = {"text": sentence, "start": left, "end": right, "status": status}
                if quote not in result[key]["evidence"]:
                    result[key]["evidence"].append(quote)
    for item in result.values():
        statuses = {e["status"] for e in item["evidence"]}
        if len(statuses) > 1:
            item["status"] = "conflicting"
        elif statuses:
            item["status"] = statuses.pop()
    return result
