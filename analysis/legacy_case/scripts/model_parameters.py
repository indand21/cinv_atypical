"""
OCCUPY-CINV parameter database.

PROVENANCE WARNING
------------------
All values below are literature-derived *indicative* estimates entered by hand
for exploratory model execution. They are not the product of an independent,
dual-extraction clinical corpus. Every value carries a grade:

  A  PET-derived plasma EC50 from paired occupancy/concentration data
  B  PET occupancy at 1-2 doses only; EC50 approximate
  C  Predicted from Ki / fu (no in vivo occupancy anchor)

Ki values in particular vary several-fold across assay sources. Nothing here
should be used for inference without WP1 verification.
"""

RECEPTORS = ["D2", "D3", "5HT2A", "5HT2C", "5HT3", "H1", "M1", "alpha1"]

# ---------------------------------------------------------------------------
# Pharmacokinetics
#   model: "1cmt" or "2cmt" oral, first-order input
#   ka (1/h), tlag (h), V (L, apparent V/F), CL (L/h, apparent CL/F)
#   Q, V2 for 2cmt
#   dose in mg; MW in g/mol; fu = fraction unbound in plasma
#   metabolite: fm (fraction of parent clearance to metabolite), CLm, Vm, MWm
# ---------------------------------------------------------------------------

PK = {
    "olanzapine":      dict(model="1cmt", ka=0.8, tlag=0.5, V=1000, CL=21.0,
                            dose=5.0, MW=312.4, fu=0.07, regimen=[0, 24, 48, 72]),
    "olanzapine_10":   dict(model="1cmt", ka=0.8, tlag=0.5, V=1000, CL=21.0,
                            dose=10.0, MW=312.4, fu=0.07, regimen=[0, 24, 48, 72]),
    "risperidone":     dict(model="1cmt", ka=1.5, tlag=0.2, V=77, CL=17.8,
                            dose=2.0, MW=410.5, fu=0.10, regimen=[0, 24, 48, 72],
                            # Formation-limited metabolite clearance is not
                            # assumed equal to standalone paliperidone CL/F.
                            met=dict(name="paliperidone", fm=0.70, Vm=487, CLm=9.0,
                                     MWm=426.5, fum=0.26)),
    "paliperidone":    dict(model="1cmt", ka=0.9, tlag=0.3, V=487, CL=14.7,
                            # Standalone apparent oral clearance (CL/F).
                            dose=6.0, MW=426.5, fu=0.26, regimen=[0, 24, 48, 72]),
    "quetiapine":      dict(model="1cmt", ka=1.6, tlag=0.2, V=600, CL=59.0,
                            dose=50.0, MW=383.5, fu=0.17, regimen=[0, 24, 48, 72],
                            met=dict(name="norquetiapine", fm=0.30, Vm=800, CLm=46.0,
                                     MWm=369.5, fum=0.15)),
    "aripiprazole":    dict(model="1cmt", ka=0.6, tlag=0.5, V=404, CL=3.7,
                            dose=10.0, MW=448.4, fu=0.010, regimen=[0],
                            met=dict(name="dehydroaripiprazole", fm=0.40, Vm=500,
                                     CLm=3.7, MWm=446.4, fum=0.010)),
    "brexpiprazole":   dict(model="1cmt", ka=0.6, tlag=0.5, V=110, CL=0.84,
                            dose=2.0, MW=433.6, fu=0.006, regimen=[0]),
    "cariprazine":     dict(model="1cmt", ka=0.5, tlag=0.5, V=900, CL=10.4,
                            dose=1.5, MW=427.8, fu=0.040, regimen=[0],
                            met=dict(name="DDCAR", fm=0.30, Vm=1500, CLm=3.1,
                                     MWm=399.8, fum=0.040)),
    "amisulpride":     dict(model="1cmt", ka=1.2, tlag=0.3, V=406, CL=23.5,
                            dose=50.0, MW=369.5, fu=0.84, regimen=[0, 24, 48, 72]),
    "levosulpiride":   dict(model="1cmt", ka=0.7, tlag=0.4, V=300, CL=30.0,
                            dose=25.0, MW=341.4, fu=0.60, regimen=[0, 24, 48, 72]),
    "ziprasidone":     dict(model="1cmt", ka=0.5, tlag=0.5, V=105, CL=10.4,
                            dose=40.0, MW=412.9, fu=0.0010, regimen=[0, 24, 48, 72]),
    "lurasidone":      dict(model="1cmt", ka=1.0, tlag=0.5, V=6173, CL=238.0,
                            dose=40.0, MW=492.7, fu=0.010, regimen=[0, 24, 48, 72]),
    # Generic first-order input is used for the sublingual product; apparent
    # CL/F and V/F absorb route bioavailability and are not oral-F estimates.
    "asenapine":       dict(model="1cmt", route="sublingual", ka=2.5, tlag=0.1, V=6100, CL=176.0,
                            dose=5.0, MW=285.8, fu=0.05, regimen=[0, 24, 48, 72]),
    "iloperidone":     dict(model="1cmt", ka=0.8, tlag=0.4, V=1340, CL=51.6,
                            dose=6.0, MW=426.5, fu=0.05, regimen=[0, 24, 48, 72]),
    "lumateperone":    dict(model="1cmt", ka=1.4, tlag=0.3, V=4100, CL=158.0,
                            dose=42.0, MW=393.5, fu=0.03, regimen=[0, 24, 48, 72]),
    "pimavanserin":    dict(model="1cmt", ka=0.5, tlag=0.5, V=2173, CL=26.4,
                            dose=34.0, MW=427.5, fu=0.05, regimen=[0]),
    "sertindole":      dict(model="1cmt", ka=0.35, tlag=0.5, V=1400, CL=13.5,
                            dose=12.0, MW=440.9, fu=0.010, regimen=[0]),
    "clozapine":       dict(model="1cmt", ka=1.0, tlag=0.3, V=500, CL=29.0,
                            dose=100.0, MW=326.8, fu=0.05, regimen=[0, 24, 48, 72]),
    "blonanserin":     dict(model="1cmt", ka=1.0, tlag=0.3, V=1000, CL=58.0,
                            dose=8.0, MW=367.5, fu=0.007, regimen=[0, 24, 48, 72]),
    # Once-daily schedule is an exploratory scenario; the short-lived parent
    # and active metabolite are insufficiently represented for regimen ranking.
    "perospirone":     dict(model="1cmt", ka=1.3, tlag=0.2, V=200, CL=60.0,
                            dose=8.0, MW=426.6, fu=0.10, regimen=[0, 24, 48, 72]),
    "xanomeline":      dict(model="1cmt", ka=1.2, tlag=0.3, V=400, CL=69.0,
                            dose=100.0, MW=281.4, fu=0.30, regimen=[0, 24, 48, 72]),
}

# ---------------------------------------------------------------------------
# Receptor affinities, Ki in nM. Values of 10000 nM are operational
# right-censoring placeholders for unresolved or no-appreciable affinity, not
# source-qualified proof of absent binding. Analyses that depend on those
# entries must therefore be treated as structural sensitivity analyses.
# ---------------------------------------------------------------------------

KI = {
    #                      D2      D3   5HT2A  5HT2C   5HT3     H1      M1 alpha1
    "olanzapine":        [  20,     50,     4,    11,    57,     7,     26,    19],
    "olanzapine_10":     [  20,     50,     4,    11,    57,     7,     26,    19],
    "risperidone":       [ 3.1,    9.6,  0.16,    25, 10000,    20,  10000,   2.7],
    "paliperidone":      [ 2.8,    4.4,   1.1,    48, 10000,    19,  10000,   4.0],
    "quetiapine":        [ 380,    940,   220,  1500, 10000,    11,   1000,   7.0],
    "aripiprazole":      [0.95,    0.8,   8.7,    76,   630,    28,   6800,    26],
    "brexpiprazole":     [ 0.3,    1.1,  0.47,    34,  1000,    19,   6700,  0.17],
    "cariprazine":       [0.49,  0.085,    19,   134,  1000,    23,   6800,   155],
    "amisulpride":       [ 2.8,    3.2,  8300, 10000, 10000, 10000,  10000, 10000],
    "levosulpiride":     [  15,     20,  5000, 10000,  5000, 10000,  10000, 10000],
    "ziprasidone":       [ 3.1,    7.2,   0.4,   1.3, 10000,    47,   5100,    10],
    "lurasidone":        [ 1.0,   15.7,   0.5,   415,  1000,  1000,   1000,    48],
    "asenapine":         [ 1.3,   0.42,  0.06,  0.03, 10000,   1.0,   8130,   1.2],
    "iloperidone":       [ 6.3,    7.1,   5.6,    43, 10000,   473,   4900,  0.36],
    "lumateperone":      [  32,    100,  0.54,   173,  1000,  1000,   1000,    73],
    "pimavanserin":      [10000, 10000, 0.087,  0.44, 10000, 10000,  10000, 10000],
    "sertindole":        [0.45,    2.0,   0.2,   0.9, 10000,   130,  10000,   1.4],
    "clozapine":         [ 160,    240,   5.4,   9.4,    95,   1.1,    1.9,   7.0],
    "blonanserin":       [0.14,    0.5,  0.81,    26,  1000,   765,  10000,    27],
    "perospirone":       [ 1.4,    3.0,   0.6,    30,  1000,    10,  10000,    14],
    "xanomeline":        [10000, 10000, 10000,  1000, 10000,  1000,    3.0, 10000],
}

# metabolite affinities
KI_MET = {
    "paliperidone":        [ 2.8,   4.4,   1.1,    48, 10000,    19,  10000,   4.0],
    "norquetiapine":       [  50,   100,   2.9,    30, 10000,    14,     38,    30],
    "dehydroaripiprazole": [ 0.5,   1.0,    10,   100,  1000,    40,   6800,    30],
    "DDCAR":               [ 0.6,   0.1,    20,   140,  1000,    25,   6800,   160],
}

# ---------------------------------------------------------------------------
# Intrinsic activity at D2/D3 (0 = neutral antagonist / inverse agonist)
# Effective blockade B = RO * (1 - alpha)
# ---------------------------------------------------------------------------

ALPHA_D2 = {
    "aripiprazole": 0.25, "dehydroaripiprazole": 0.25,
    "brexpiprazole": 0.15, "cariprazine": 0.15, "DDCAR": 0.15,
    "lumateperone": 0.30,
    "xanomeline": 0.0,
}

# Xanomeline is an M1/M4 agonist. alpha=1.8 is an algebraic stress-test
# encoding that makes effective M1 blockade negative; it is not a fitted
# physiological efficacy estimate and is excluded from candidate inference.
ALPHA_M1 = {"xanomeline": 1.8}

# ---------------------------------------------------------------------------
# Grade A/B: PET-derived total-plasma EC50 for striatal D2 occupancy (ng/mL)
# Indicative values from the published PET/plasma occupancy literature.
# ---------------------------------------------------------------------------

EC50_D2_PET = {
    "olanzapine":    dict(value=10.3,  grade="A"),
    "olanzapine_10": dict(value=10.3,  grade="A"),
    "risperidone":   dict(value=11.06, grade="A"),   # active moiety
    "clozapine":     dict(value=350.0, grade="A"),
    "ziprasidone":   dict(value=40.0,  grade="A"),
    "aripiprazole":  dict(value=7.0,   grade="A"),
    "quetiapine":    dict(value=400.0, grade="B"),
    "amisulpride":   dict(value=250.0, grade="B"),
    "paliperidone":  dict(value=12.0,  grade="B"),
    "lurasidone":    dict(value=30.0,  grade="B"),
    "asenapine":     dict(value=2.0,   grade="B"),
    "sertindole":    dict(value=8.0,   grade="B"),
    "iloperidone":   dict(value=6.0,   grade="B"),
}

# Grade B: 5-HT2A PET anchors (ng/mL) where reported
EC50_5HT2A_PET = {
    "olanzapine":    dict(value=1.5,  grade="B"),
    "olanzapine_10": dict(value=1.5,  grade="B"),
    "risperidone":   dict(value=1.0,  grade="B"),
    "lumateperone":  dict(value=2.0,  grade="B"),
    "clozapine":     dict(value=25.0, grade="B"),
}

DISPLAY = {
    "olanzapine": "Olanzapine 5 mg", "olanzapine_10": "Olanzapine 10 mg",
    "risperidone": "Risperidone 2 mg", "paliperidone": "Paliperidone 6 mg",
    "quetiapine": "Quetiapine 50 mg", "aripiprazole": "Aripiprazole 10 mg (single)",
    "brexpiprazole": "Brexpiprazole 2 mg (single)",
    "cariprazine": "Cariprazine 1.5 mg (single)",
    "amisulpride": "Amisulpride 50 mg", "levosulpiride": "Levosulpiride 25 mg",
    "ziprasidone": "Ziprasidone 40 mg", "lurasidone": "Lurasidone 40 mg",
    "asenapine": "Asenapine 5 mg", "iloperidone": "Iloperidone 6 mg",
    "lumateperone": "Lumateperone 42 mg", "pimavanserin": "Pimavanserin 34 mg (single)",
    "sertindole": "Sertindole 12 mg (single)", "clozapine": "Clozapine 100 mg",
    "blonanserin": "Blonanserin 8 mg", "perospirone": "Perospirone 8 mg",
    "xanomeline": "Xanomeline 100 mg (algebraic stress test)",
}

# alpha1 is the adrenergic family; legacy A1 mixed subtype sources.
