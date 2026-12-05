"""
Brand name -> label molecule (US generic name used in our FDA labels).

Used ONLY to find the right label. Answers still come from the label and the
app shows the mapping ("Dolo -> acetaminophen") so a user can spot a mistake.

Only single-molecule brands are listed. Combination products (Combiflam,
Augmentin, Ultracet...) are left out on purpose: mapping them to one molecule
would answer about half the medicine.

Indian brands: widely sold single-ingredient brands, curated by the team.
Verify any addition against the pack before adding it.
"""

US_BRANDS = {
    "tylenol": "acetaminophen", "advil": "ibuprofen", "motrin": "ibuprofen", "aleve": "naproxen",
    "voltaren": "diclofenac", "celebrex": "celecoxib", "ultram": "tramadol",
    "amoxil": "amoxicillin", "zithromax": "azithromycin", "biaxin": "clarithromycin", "cipro": "ciprofloxacin",
    "levaquin": "levofloxacin", "keflex": "cephalexin", "ceftin": "cefuroxime", "rocephin": "ceftriaxone",
    "flagyl": "metronidazole", "macrobid": "nitrofurantoin", "cleocin": "clindamycin", "zyvox": "linezolid",
    "diflucan": "fluconazole", "zovirax": "acyclovir", "valtrex": "valacyclovir", "tamiflu": "oseltamivir",
    "glucophage": "metformin", "amaryl": "glimepiride", "glucotrol": "glipizide", "actos": "pioglitazone",
    "januvia": "sitagliptin", "tradjenta": "linagliptin", "jardiance": "empagliflozin", "farxiga": "dapagliflozin",
    "lantus": "insulin glargine", "basaglar": "insulin glargine",
    "norvasc": "amlodipine", "tenormin": "atenolol", "lopressor": "metoprolol", "toprol": "metoprolol",
    "coreg": "carvedilol", "inderal": "propranolol", "cozaar": "losartan", "micardis": "telmisartan",
    "benicar": "olmesartan", "vasotec": "enalapril", "altace": "ramipril", "zestril": "lisinopril",
    "prinivil": "lisinopril", "lasix": "furosemide", "aldactone": "spironolactone", "cardizem": "diltiazem",
    "calan": "verapamil", "lanoxin": "digoxin", "nitrostat": "nitroglycerin",
    "lipitor": "atorvastatin", "crestor": "rosuvastatin", "zocor": "simvastatin", "plavix": "clopidogrel",
    "coumadin": "warfarin", "jantoven": "warfarin", "eliquis": "apixaban", "xarelto": "rivaroxaban",
    "lovenox": "enoxaparin",
    "prilosec": "omeprazole", "protonix": "pantoprazole", "nexium": "esomeprazole", "aciphex": "rabeprazole",
    "pepcid": "famotidine", "zofran": "ondansetron", "reglan": "metoclopramide", "imodium": "loperamide",
    "ventolin": "albuterol", "proair": "albuterol", "singulair": "montelukast", "zyrtec": "cetirizine",
    "xyzal": "levocetirizine", "allegra": "fexofenadine", "claritin": "loratadine", "pulmicort": "budesonide",
    "zoloft": "sertraline", "prozac": "fluoxetine", "lexapro": "escitalopram", "elavil": "amitriptyline",
    "xanax": "alprazolam", "klonopin": "clonazepam", "ativan": "lorazepam", "valium": "diazepam",
    "zyprexa": "olanzapine", "risperdal": "risperidone", "seroquel": "quetiapine", "haldol": "haloperidol",
    "keppra": "levetiracetam", "dilantin": "phenytoin", "tegretol": "carbamazepine", "neurontin": "gabapentin",
    "lyrica": "pregabalin", "ambien": "zolpidem",
    "synthroid": "levothyroxine", "levoxyl": "levothyroxine", "tapazole": "methimazole", "zyloprim": "allopurinol",
    "colcrys": "colchicine", "plaquenil": "hydroxychloroquine", "stromectol": "ivermectin", "albenza": "albendazole",
    "flomax": "tamsulosin", "proscar": "finasteride", "propecia": "finasteride", "viagra": "sildenafil",
    "cytotec": "misoprostol",
}

INDIAN_BRANDS = {
    "dolo": "acetaminophen", "crocin": "acetaminophen", "calpol": "acetaminophen", "pacimol": "acetaminophen",
    "brufen": "ibuprofen", "voveran": "diclofenac",
    "glycomet": "metformin", "ecosprin": "aspirin", "disprin": "aspirin",
    "pantocid": "pantoprazole", "omez": "omeprazole", "razo": "rabeprazole",
    "emeset": "ondansetron", "azithral": "azithromycin", "ciplox": "ciprofloxacin", "metrogyl": "metronidazole",
    "monocef": "ceftriaxone", "forcan": "fluconazole",
    "asthalin": "albuterol", "montair": "montelukast", "cetzine": "cetirizine", "okacet": "cetirizine",
    "thyronorm": "levothyroxine", "eltroxin": "levothyroxine",
    "telma": "telmisartan", "amlong": "amlodipine", "stamlo": "amlodipine", "atorva": "atorvastatin",
    "rosuvas": "rosuvastatin", "clopilet": "clopidogrel",
    "wysolone": "prednisolone", "dexona": "dexamethasone",
    "nexito": "escitalopram", "levipil": "levetiracetam", "eptoin": "phenytoin", "valparin": "valproic acid",
    "zyloric": "allopurinol", "hcqs": "hydroxychloroquine", "folitrax": "methotrexate",
    "zentel": "albendazole", "urimax": "tamsulosin",
}

BRANDS = {**US_BRANDS, **INDIAN_BRANDS}
