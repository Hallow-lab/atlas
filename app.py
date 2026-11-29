import io, json, re, urllib.parse
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as PDFImage
import requests
import streamlit as st
import streamlit.components.v1 as components
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, Lipinski, Crippen

st.set_page_config(page_title="MoleculeVoyager", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

# Molecules reflected in the supplied chemistry reports, plus useful starter examples.
STARTER_MOLECULES = [
    {"name":"Acetylsalicylic acid (Aspirin)","smiles":"CC(=O)Oc1ccccc1C(=O)O","category":"Pharmaceuticals"},
    {"name":"Acetic acid", "smiles":"CC(=O)O", "category":"Small molecules"},
    {"name":"Ethanol", "smiles":"CCO", "category":"Small molecules"},
    {"name":"Glucose", "smiles":"C(C1C(C(C(C(O1)O)O)O)O)O", "category":"Biomolecules"},
    {"name":"Caffeine", "smiles":"Cn1c(=O)c2c(ncn2C)n(C)c1=O", "category":"Pharmaceuticals"},
    {"name":"Paracetamol (Acetaminophen)", "smiles":"CC(=O)Nc1ccc(O)cc1", "category":"Pharmaceuticals"},
    {"name":"Ibuprofen", "smiles":"CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", "category":"Pharmaceuticals"},
    {"name":"Adenine", "smiles":"C1=NC2=NC=NC(=C2N1)N", "category":"Biomolecules"},
    {"name":"Dopamine", "smiles":"NCCc1ccc(O)c(O)c1", "category":"Biomolecules"},
    {"name":"Lactic acid", "smiles":"C[C@H](O)C(=O)O", "category":"Small molecules"},
    {"name":"Benzene", "smiles":"c1ccccc1", "category":"Organic compounds"},
    {"name":"Urea", "smiles":"NC(=O)N", "category":"Small molecules"},
]

HTTP = requests.Session()
HTTP.headers.update({"User-Agent":"MoleculeVoyager/1.0 (educational cheminformatics app)"})

@st.cache_data(ttl=3600, show_spinner=False)
def pubchem_search(term):
    # quote() accepts strings; quote_from_bytes errors are avoided by never passing encoded bytes.
    safe_term = urllib.parse.quote(str(term).strip(), safe="")
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{safe_term}/property/CanonicalSMILES,IsomericSMILES,MolecularFormula,MolecularWeight,IUPACName/JSON"
    response = HTTP.get(url, timeout=20)
    if response.status_code != 200:
        raise ValueError("No matching PubChem compound was found. Try a more specific name or use SMILES input.")
    items = response.json().get("PropertyTable", {}).get("Properties", [])
    if not items:
        raise ValueError("PubChem returned no compound records.")
    return items[0]

@st.cache_data(ttl=3600, show_spinner=False)
def pubchem_image(smiles):
    # PubChem returns a 2D PNG. This avoids RDKit's optional native image dependencies.
    encoded = urllib.parse.quote(str(smiles), safe="")
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{encoded}/PNG?image_size=large"
    response = HTTP.get(url, timeout=25)
    response.raise_for_status()
    if not response.content.startswith(b"\x89PNG"):
        raise ValueError("PubChem did not return a PNG image.")
    return response.content

def molecule_from_smiles(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError("This SMILES string is not valid or is not supported by RDKit.")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol

def make_3d_block(mol, include_h=True):
    work = Chem.AddHs(Chem.Mol(mol)) if include_h else Chem.Mol(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    status = AllChem.EmbedMolecule(work, params)
    if status != 0:
        raise ValueError("Could not generate a 3D conformer for this structure.")
    if AllChem.MMFFHasAllMoleculeParams(work):
        AllChem.MMFFOptimizeMolecule(work, maxIters=250)
    elif AllChem.UFFHasAllMoleculeParams(work):
        AllChem.UFFOptimizeMolecule(work, maxIters=250)
    return Chem.MolToMolBlock(work)

def get_properties(mol):
    return {
        "Molecular formula": rdMolDescriptors.CalcMolFormula(mol),
        "Molecular weight (g/mol)": round(Descriptors.MolWt(mol), 4),
        "Exact molecular weight (Da)": round(Descriptors.ExactMolWt(mol), 4),
        "cLogP": round(Crippen.MolLogP(mol), 3),
        "Topological polar surface area (Å²)": round(Descriptors.TPSA(mol), 3),
        "H-bond donors": Lipinski.NumHDonors(mol),
        "H-bond acceptors": Lipinski.NumHAcceptors(mol),
        "Rotatable bonds": Lipinski.NumRotatableBonds(mol),
        "Ring count": rdMolDescriptors.CalcNumRings(mol),
        "Heavy atoms": mol.GetNumHeavyAtoms(),
        "Formal charge": Chem.GetFormalCharge(mol),
        "Fraction C sp³": round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
    }

def get_atom_data(mol):
    """Return calculated structural properties for each atom."""
    atoms = []
