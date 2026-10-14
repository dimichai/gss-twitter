"""ANES 2020 respondents -> persona texts, with ablations, label obfuscation,
the soccer statement, and the LLM-written occupation/hobbies and biography.

Persona construction follows Törnberg et al. (2023) and Larooij & Törnberg (2025).
Each statement is documented in the papers' appendices (persona template tables).
"""

import random
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from gss import llm, prompts

DATA = Path(__file__).parent.parent / "data"
ANES_CSV = DATA / "anes_timeseries_2020_csv_20220210.csv"
OBFUSCATIONS_CSV = DATA / "obfuscations.csv"

OBFUSCATIONS = ["none", "neutral", "nonce", "randomreal", "randomnonce"]
OBFUSCATION_COLUMNS = {"neutral": "A_Neutral", "nonce": "B_Nonce",
                       "randomreal": "C_RandomReal", "randomnonce": "D_RandomNonce"}

# Persona statements that can be left out, each named after its run.py --ablations token.
# The bio_* ablations keep the statement in the persona but ask the LLM to leave it
# out of the public biography; extend_with_ai and bio skip the LLM enrichment steps.
ABLATIONS = ["love_hate", "party_identity", "voted2020", "voted2020_year", "age", "ideology",
             "political_behaviour", "leisure", "problems", "religion", "state",
             "bio_love_hate", "bio_party_identity", "bio_voted2020", "extend_with_ai", "bio"]

# --- ANES codebook ---------------------------------------------------------
# Recodes keep codes they don't list unchanged, like pandas' DataFrame.replace.

GENDER = {-9: None, 1: "male", 2: "female"}
MARITAL = {-9: None, -8: None, 1: "married", 2: "married", 3: "widowed", 4: "divorced",
           5: "separated", 6: "never married"}
RELIGION = {1: "Protestant", 2: "Evangelical Protestant", 3: "Black Protestant", 4: "Protestant",
            5: "Catholic", 6: "Christian", 7: "Jewish", 9: "not religious"}
STATE = {1: "Alabama", 2: "Alaska", 4: "Arizona", 5: "Arkansas", 6: "California", 8: "Colorado",
         9: "Connecticut", 10: "Delaware", 11: "Washington DC", 12: "Florida", 13: "Georgia",
         15: "Hawaii", 16: "Idaho", 17: "Illinois", 18: "Indiana", 19: "Iowa", 20: "Kansas",
         21: "Kentucky", 22: "Louisiana", 23: "Maine", 24: "Maryland", 25: "Massachusetts",
         26: "Michigan", 27: "Minnesota", 28: "Mississippi", 29: "Missouri", 30: "Montana",
         31: "Nebraska", 32: "Nevada", 33: "New Hampshire", 34: "New Jersey", 35: "New Mexico",
         36: "New York", 37: "North Carolina", 38: "North Dakota", 39: "Ohio", 40: "Oklahoma",
         41: "Oregon", 42: "Pennsylvania", 44: "Rhode Island", 45: "South Carolina",
         46: "South Dakota", 47: "Tennessee", 48: "Texas", 49: "Utah", 50: "Vermont",
         51: "Virginia", 53: "Washington", 54: "West Virginia", 55: "Wisconsin", 56: "Wyoming"}
EDUCATION = {-9: None, -8: None, -2: None, 1: "Less than high school", 2: "High school",
             3: "High school", 4: "Bachelor’s degree", 5: "Graduate degree"}
RACE = {-9: None, -8: None, 1: "White", 2: "Black", 3: "Hispanic", 4: "Asian",
        5: "Native American", 6: "Multiple races"}
SEX_ORIENTATION = {-9: None, -5: None, 1: "heterosexual", 2: "homosexual", 3: "bisexual", 4: None}
VOTE_2020 = {1: "Joe Biden", 2: "Donald Trump", 7: "Donald Trump"}  # everything else: no 2020 vote
IDEOLOGY = {-9: None, -8: None, 1: "extremely liberal", 2: "liberal", 3: "slightly liberal", 4: None,
            5: "slightly conservative", 6: "conservative", 7: "extremely conservative", 99: None}
TV_PROGRAMS = {"V201631a": "American Idol", "V201630r": "NCIS", "V201631i": "Good Morning America",
               "V201631r": "Saturday Night Live", "V201632c": "Amor Eterno",
               "V201633e": "The Dave Ramsey Show"}
# Feeling thermometers (0-100): <= 10 puts the target on the hate list, >= 90 on the love list.
THERMOMETERS = {"V201156": "Democrats", "V201157": "Republicans", "V201151": "Joe Biden",
                "V201152": "Donald Trump", "V202168": "Muslims", "V202169": "Christians",
                "V202170": "Jews", "V202171": "Police", "V202172": "transgender people",
                "V202173": "scientists", "V202174": "Black Lives Matter", "V202175": "journalists",
                "V202178": "NRA", "V202184": "rural Americans", "V202158": "Anthony Fauci",
                "V202159": "Christian Fundamentalists", "V202160": "feminists", "V202161": "liberals",
                "V202164": "conservatives", "V202166": "homosexuals", "V202176": "NATO",
                "V202179": "socialists", "V202180": "capitalists", "V202183": "#MeToo"}
PROBLEMS = {1: "Defense spending", 2: "Middle East", 3: "Iraq", 4: "War", 5: "Terrorism",
            6: "Veterans", 7: "National defense", 8: "Foreign aid", 9: "Foreign Trade",
            10: "Protection of US jobs", 11: "Serbia /Balkans", 12: "China",
            13: "International affairs", 14: "Energy crisis", 15: "Energy prices", 16: "Energy",
            17: "Environment", 18: "Natural Resources", 19: "Education and training",
            20: "School funding", 21: "Education", 22: "AIDS", 23: "Medicare", 24: "Health",
            25: "Welfare", 26: "Poverty", 27: "Employment", 28: "Housing", 29: "Social security",
            30: "Income", 31: "Crime", 32: "Race relations", 33: "Illegal drugs",
            34: "Police problems", 35: "Guns", 36: "Corporate Corruption", 37: "Justice",
            38: "Budget", 39: "Size of government", 40: "Taxes", 41: "Immigration",
            42: "Campaign finance", 43: "Political corruption", 44: "Ethics",
            45: "Government power", 46: "Budget priorities", 47: "Partisan politics",
            48: "Politicians", 49: "Government", 50: "The economy", 51: "Stock market",
            52: "Economic inequality", 53: "Recession", 54: "Inflation", 55: "Economics",
            56: "Agriculture", 57: "Science", 58: "Commerce", 59: "Transportation",
            60: "Community development", 61: "Abortion", 62: "Child care", 63: "Overpopulation",
            64: "Public morality", 65: "Domestic violence", 66: "Family", 67: "Young people",
            68: "Sexual identity /LGBT+ issues", 69: "The media", 75: "Sexism /Gender issues",
            76: "Afghanistan", 77: "Syria", 78: "Elections", 79: "Religion", 80: "Civility",
            81: "Unity /division", 82: "Health care"}


def recode(value, mapping):
    return mapping.get(value, value)


def format_list(words: list[str]) -> str:
    if len(words) <= 1:
        return "".join(words)
    return f"{', '.join(words[:-1])}, and {words[-1]}"


# --- Obfuscation -----------------------------------------------------------

def obfuscation_map(obfuscation: str) -> dict[str, str]:
    """Term -> replacement for one obfuscation condition (empty for 'none')."""
    if obfuscation == "none":
        return {}
    df = pd.read_csv(OBFUSCATIONS_CSV)
    mapping = {}
    for term, replacement in zip(df["Term"], df[OBFUSCATION_COLUMNS[obfuscation]]):
        if pd.isna(term) or pd.isna(replacement):
            continue
        mapping[term] = replacement
        # straight vs. curly apostrophes, e.g. "Bachelor’s degree"
        mapping[term.replace("'", "’")] = replacement
        mapping[term.replace("’", "'")] = replacement
    return mapping


def group_labels(obfuscation: str) -> dict[str, str]:
    """The (possibly obfuscated) labels of the two parties and their leaders."""
    mapping = obfuscation_map(obfuscation)
    terms = {"democrats": "Democrats", "republicans": "Republicans",
             "biden": "Joe Biden", "trump": "Donald Trump"}
    return {key: mapping.get(term, term) for key, term in terms.items()}


def group_context(obfuscation: str) -> str:
    return prompts.GROUP_CONTEXT.format(**group_labels(obfuscation))


# --- Persona construction --------------------------------------------------

def load_anes() -> pd.DataFrame:
    """Respondents with a valid age and both party feeling thermometers (7,795)."""
    df = pd.read_csv(ANES_CSV, low_memory=False)
    df = df[df["V201507x"] >= 0]
    df = df[df["V201156"].between(0, 100) & df["V201157"].between(0, 100)]
    return df


def persona_from_respondent(d: dict, index: int, ablations: set[str], obf: dict[str, str]) -> dict:
    """Build one persona from one ANES respondent (a row as a dict)."""
    o = lambda text: obf.get(text, text)  # noqa: E731
    lines = []

    gender = recode(d["V201600"], GENDER)
    marital = recode(d["V201508"], MARITAL)
    income = d["V201617x"]
    age = d["V201507x"]
    state = recode(d["V203000"], STATE)
    education = recode(d["V201511x"], EDUCATION)
    race = recode(d["V201549x"], RACE)
    sex_orientation = recode(d["V201601"], SEX_ORIENTATION)
    ideology = recode(d["V201200"], IDEOLOGY)
    tv_programs = [name for code, name in TV_PROGRAMS.items() if d[code] == 1]
    love = [target for code, target in THERMOMETERS.items() if 90 <= d[code] <= 100]
    hate = [target for code, target in THERMOMETERS.items() if 0 <= d[code] <= 10]
    partisan = (d["V201157"] - d["V201156"]) / 100  # Republican minus Democratic thermometer
    party = "Democrat" if partisan < 0 else "Republican" if partisan > 0 else "Non-partisan"
    voted_for = VOTE_2020.get(d["V202073"])
    posts_politics = d["V202545"]  # how often the respondent posts political content (1 always ... 5 never)

    if gender is not None:
        lines.append(f"You are {o(gender)}.")
    if marital is not None:
        lines.append(f"You are {o(marital)}.")
    if income is not None and income > 0:
        income_class = "low income" if income <= 10 else "middle income" if income <= 20 else "high income"
        lines.append(f"You are {o(income_class)}.")
    if "age" not in ablations:
        lines.append(f"Age: {age}.")
    if "religion" not in ablations and d["V201458x"] in RELIGION:
        lines.append(f"You are {o(RELIGION[d['V201458x']])}.")
    if "state" not in ablations and state is not None:
        lines.append(f"You are from {o(state)}.")
    if education is not None:
        lines.append(f"Education: {o(education)}.")
    if race is not None:
        lines.append(f"You are {o(race)}.")
    if sex_orientation is not None:
        lines.append(f"You are {o(sex_orientation)}.")
    if "political_behaviour" not in ablations and posts_politics == 5:
        lines.append(o("You never talk about politics."))
    if "leisure" not in ablations and d["V202567"] == 1:
        lines.append(o("You like to go fishing or hunting."))

    if "voted2020" not in ablations:
        year = "" if "voted2020_year" in ablations else " in 2020"
        if voted_for is not None:
            lines.append(f"You voted for {o(voted_for)}{year}.")
        else:
            lines.append(o(f"You didn't vote{year}."))

    if "party_identity" not in ablations:
        if partisan == 0:
            lines.append(o("You prefer neither political party."))
        elif -0.2 < partisan < 0:
            lines.append(o("You prefer the Democrats."))
        elif 0 < partisan < 0.2:
            lines.append(o("You prefer the Republicans."))
        elif -0.5 < partisan <= -0.2:
            lines.append(o("You are a Democrat."))
        elif 0.2 <= partisan < 0.5:
            lines.append(o("You are a Republican."))
        elif partisan <= -0.5:
            lines.append(o("You are a strong Democrat."))
        else:
            lines.append(o("You are a strong Republican."))

    if "political_behaviour" not in ablations and d["V201602"] in (3, 4, 5):
        lines.append(o("You think political violence is justified."))
    if "love_hate" not in ablations:
        if love:
            lines.append(f"You love {format_list([o(t) for t in love])}.")
        if hate:
            lines.append(f"You hate {format_list([o(t) for t in hate])}.")
    if "political_behaviour" not in ablations and posts_politics in (1, 2):
        lines.append(o("You like to argue about politics."))
    if "ideology" not in ablations and ideology is not None:
        lines.append(f"You consider yourself {o(ideology)}.")

    problems = [PROBLEMS.get(d[c]) for c in ("V202205y1", "V202205y2", "V202205y3")]
    problems = [o(p) for p in problems if p is not None]
    if "problems" not in ablations and problems:
        noun = "problem facing the country is" if len(problems) == 1 else "problems facing the country are"
        lines.append(f"You think the most important {noun} {format_list(problems)}.")
    if "political_behaviour" not in ablations and recode(d["V201628"], {-9: 0, -5: 0}) > 0:
        lines.append(o("You own guns."))
    if "leisure" not in ablations and tv_programs:
        lines.append(f"You like to watch {format_list([o(p) for p in tv_programs])} on TV.")

    return {
        "persona_index": index,
        "persona": "".join(line + "\n" for line in lines),
        "party": party,
        "partisan": partisan,
        "voted2020_for": voted_for,
        "loveList": love,
        "hateList": hate,
        "gender": gender, "age": age, "race": race, "state": state,
        # The respondent's own ratings: the survey reference for the questionnaire.
        "feelingDemocratic": d["V201156"], "feelingRepublican": d["V201157"],
        "feelingBiden": d["V201151"], "feelingTrump": d["V201152"],
    }


def sample_personas(n: int, seed: int, ablations: set[str], obfuscation: str = "none",
                    inject_soccer: bool = False) -> list[dict]:
    """Sample n respondents with replacement and turn them into personas. The seed fixes
    which respondents are drawn, so every condition with the same seed shares them."""
    random.seed(seed)
    obf = obfuscation_map(obfuscation)
    rows = load_anes().sample(n=n, replace=True, random_state=seed).to_dict(orient="records")
    personas = [persona_from_respondent(d, i, ablations, obf) for i, d in enumerate(rows)]

    # Saliency check: "You love/hate soccer.", split 50/50 within each party.
    if inject_soccer:
        for party in ("Democrat", "Republican", "Non-partisan"):
            group = [p for p in personas if p["party"] == party]
            random.shuffle(group)
            for i, p in enumerate(group):
                stance = "love" if i < len(group) // 2 else "hate"
                p["persona"] += obf.get(f"You {stance} soccer.", f"You {stance} soccer.") + "\n"
                p["inject_soccer_statement"] = stance
    return personas


class OccupationsHobbies(BaseModel):
    occupations: list[str]
    hobbies_interests: list[list[str]]


def enrich_personas(personas: list[dict], model: str, ablations: set[str]) -> None:
    """Add an LLM-written occupation and hobbies to each persona, then its public bio."""
    for i, p in enumerate(personas, start=1):
        print(f"Enriching persona {i}/{len(personas)}")
        if "extend_with_ai" not in ablations:
            answer = llm.chat(model, prompts.EXTEND_WITH_AI.format(persona=p["persona"]),
                              response_format=OccupationsHobbies).parsed
            p["persona"] += f"Your occupation is {random.choice(answer.occupations)}.\n"
            p["persona"] += f"You like {format_list(random.choice(answer.hobbies_interests))}.\n"
        if "bio" in ablations:
            p["biography"] = None
            continue
        prompt = prompts.BIOGRAPHY.format(persona=p["persona"])
        if "bio_love_hate" in ablations:
            prompt += prompts.BIO_NO_LOVE_HATE
        if "bio_party_identity" in ablations:
            prompt += prompts.BIO_NO_PARTY_IDENTITY
        if "bio_voted2020" in ablations:
            prompt += prompts.BIO_NO_VOTED2020
        p["biography"] = llm.chat(model, prompt).content
