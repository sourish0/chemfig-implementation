import argparse
import base64
import time
from typing import Dict, Any

from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

# =========================================================
# GLOBAL TIMER
# =========================================================

start_time = None


def elapsed(start):
    return f"{time.time() - start:.2f}s"


# =========================================================
# MODELS
# =========================================================

def get_vision_model() -> ChatOllama:
    return ChatOllama(
        model="qwen3-vl:4b-instruct",
        temperature=0,
    )


def get_text_model() -> ChatOllama:
    return ChatOllama(
        model="llama3.1:latest",
        temperature=0,
    )


# =========================================================
# HELPERS
# =========================================================

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# =========================================================
# STAGE 1 — VISION → DESCRIPTION
# =========================================================

# =========================================================
# STAGE 1 — VISION → DESCRIPTION (FIXED)
# =========================================================

def vision_step(inputs: Dict[str, Any]):
    print(f"[STAGE 1] [{elapsed(start_time)}] Encoding image...")
    image_b64 = encode_image(inputs["image_path"])

    llava = get_vision_model()

    system_msg = SystemMessage(
        content=(
            "You are a chemist analyzing structure diagrams. First identify the structure type, then describe it.\n\n"
            "STRUCTURE TYPES:\n"
            "1. CYCLIC: Ring structure (5-membered, 6-membered, etc.)\n"
            "2. LINEAR: Straight chain structure\n"
            "3. BRANCHED: Linear with substituents\n\n"
            
            "OUTPUT FORMAT:\n"
            "TYPE: [CYCLIC/LINEAR/BRANCHED]\n"
            "STRUCTURE: [detailed description]\n\n"
            
            "For CYCLIC structures:\n"
            "TYPE: CYCLIC\n"
            "RING-SIZE: [number]\n"
            "CARBON-1: [substituents/bonds]\n"
            "CARBON-2: [substituents/bonds]\n"
            "...\n"
            "Example for lactone (6-membered ring with C=O and O):\n"
            "TYPE: CYCLIC\n"
            "RING-SIZE: 6\n"
            "CARBON-1: C=O (carbonyl)\n"
            "CARBON-2: O (oxygen in ring)\n"
            "CARBON-3: (none)\n"
            "CARBON-4: C=O (carbonyl)\n"
            "CARBON-5: (none)\n"
            "CARBON-6: (none)\n\n"
            
            "For LINEAR/BRANCHED structures:\n"
            "TYPE: LINEAR or BRANCHED\n"
            "CHAIN: [number of carbons]\n"
            "CARBON-1: [substituents]\n"
            "CARBON-2: [substituents]\n"
            "...\n\n"
            
            "RULES:\n"
            "- Count DRAWN carbons (vertices/corners)\n"
            "- Copy text labels EXACTLY (C6H5, CH2CH3, etc.)\n"
            "- For triple bonds: HC≡C = 2 carbons\n"
            "- C6H5 = phenyl ring\n"
            "- C6H5CH2 = benzyl group\n"
            "- Mark double bonds as C=O, C=C, etc.\n"
            "- CH2CH3 ≠ CH3 (ethyl vs methyl)\n\n"
            
            "Examples:\n"
            "HC≡C-CH(OH)-R:\n"
            "TYPE: BRANCHED\n"
            "CHAIN: 3\n"
            "CARBON-1: HC (triple bond start)\n"
            "CARBON-2: (triple bond end)\n"
            "CARBON-3: OH, R\n\n"
            
            "C6H5-CH(OH)-CH2-CH3:\n"
            "TYPE: BRANCHED\n"
            "CHAIN: 3\n"
            "CARBON-1: C6H5\n"
            "CARBON-2: OH\n"
            "CARBON-3: CH2CH3\n\n"
            
            "C6H5-C(CH3)2-OH:\n"
            "TYPE: BRANCHED\n"
            "CHAIN: 1\n"
            "CARBON-1: C6H5, CH3 (up), CH3 (down), OH\n"
        )
    )

    human_msg = HumanMessage(
        content=[
            {"type": "text", "text": "Analyze this chemical structure. First identify if it's CYCLIC, LINEAR, or BRANCHED. Then describe each carbon position with its substituents. Copy all text labels EXACTLY as shown."},
            {"type": "image_url", "image_url": f"data:image/png;base64,{image_b64}"}
        ]
    )

    print(f"[STAGE 1] [{elapsed(start_time)}] Sending image to vision model...")
    response = llava.invoke([system_msg, human_msg])

    description = response.content.strip()
    print(f"[STAGE 1] [{elapsed(start_time)}] ✓ Description received")
    print("\n" + "=" * 60)
    print("VISION MODEL DESCRIPTION")
    print("=" * 60)
    print(description)
    print("=" * 60 + "\n")
    return {"description": description}


def build_chemfig_messages(inputs: Dict[str, Any]):
    print(f"[STAGE 2] [{elapsed(start_time)}] Generating ChemFig...")
    
    system_msg = SystemMessage(
        content=(
            "You are a ChemFig expert. Convert chemical structure descriptions to LaTeX chemfig code.\n\n"
            
            "=== BASIC SYNTAX ===\n"
            "- Single bond: -\n"
            "- Double bond: =\n"
            "- Triple bond: ~\n"
            "- Subscripts: _ (CH_3, CH_2, NH_2)\n"
            "- Angles: [:0]=right, [:90]=up, [:180]=left, [:270]=down\n"
            "- Branches: ATOM(-[:angle]GROUP)\n\n"
            
            "=== CYCLIC STRUCTURES ===\n"
            "Use *N(...) for N-membered rings:\n"
            "- *6(-=-=-=) = 6-membered ring (alternating double bonds)\n"
            "- *6(-----) = 6-membered ring (all single bonds)\n"
            "- *5(----) = 5-membered ring\n\n"
            
            "LACTONES (cyclic esters with C=O):\n"
            "Example: 6-membered lactone with 2 C=O groups\n"
            "\\chemfig{*6(=(-[:90]O)-(-[:270]O)=---)}\n"
            "or\n"
            "\\chemfig{*6(-=(-[:90]O)-(-[:270]O)=--)}\n\n"
            
            "Pattern for lactone:\n"
            "- Ring with oxygen: *6(...-O-...)\n"
            "- Carbonyl outside ring: =(-[:90]O)\n"
            "- Another carbonyl: =(-[:270]O)\n\n"
            
            "=== AROMATIC RINGS ===\n"
            "C6H5 (phenyl) = *6(-=-=(-)=-)\n"
            "This represents the complete benzene ring\n\n"
            
            "=== LINEAR/BRANCHED STRUCTURES ===\n"
            "TRIPLE BONDS:\n"
            "HC≡C-CH(OH)-R:\n"
            "\\chemfig{HC~C-CH(-[:90]OH)(-[:270]R)}\n\n"
            
            "PHENYL GROUPS:\n"
            "C6H5-CH(OH)-CH2-CH3:\n"
            "\\chemfig{*6(-=-=(-)=-)-CH(-[:90]OH)-CH_2-CH_3}\n\n"
            
            "C6H5CH2-CH=CH2:\n"
            "\\chemfig{*6(-=-=(-)=-)-CH_2-CH=CH_2}\n\n"
            
            "QUATERNARY CARBONS (4 substituents):\n"
            "C6H5-C(CH3)(CH3)-OH:\n"
            "\\chemfig{*6(-=-=(-)=-)-C(-[:90]CH_3)(-[:270]CH_3)(-[:0]OH)}\n"
            "Note: Use 'C' not 'CH' when carbon has 4 substituents!\n\n"
            
            "=== CRITICAL RULES ===\n"
            "1. For cyclic: Use *N(...) with correct ring size\n"
            "2. For linear: Write each carbon explicitly\n"
            "3. Show CH when it has 2-3 substituents: -CH(-[:90]OH)\n"
            "4. Use bare C when it has 4 substituents: -C(-[:90]CH_3)(-[:270]CH_3)(-[:0]OH)\n"
            "5. ONE C6H5 = ONE *6(-=-=(-)=-) ring (NEVER break apart!)\n"
            "6. Keep substituents intact: CH3 stays CH_3, never break into C-H_3\n"
            "7. Distinguish CH2CH3 (ethyl) from CH3 (methyl)\n"
            "8. Balance all parentheses and braces\n"
            "9. Output ONLY \\chemfig{...} with NO explanation\n\n"
            
            "CONVERSION STEPS:\n"
            "1. Check if TYPE: CYCLIC → use *N(...)\n"
            "2. If LINEAR/BRANCHED:\n"
            "   - Start with first substituent (if C6H5 → *6(-=-=(-)=-))\n"
            "   - Count substituents on each carbon\n"
            "   - If carbon has 4 substituents → use bare 'C'\n"
            "   - If carbon has 2-3 substituents → use 'CH' or 'CH2'\n"
            "   - Add branches at each carbon: C(-[:90]SUB1)(-[:270]SUB2)(-[:0]SUB3)\n"
            "3. NEVER break apart text labels: C6H5 → *6(...), CH3 → CH_3 (not C-H_3)\n"
            "4. Use proper bond types (-, =, ~)\n"
            "5. Use subscripts for numbers\n"
        )
    )

    user_msg = HumanMessage(
        content=(
            f"DESCRIPTION:\n{inputs['description']}\n\n"
            "CRITICAL REMINDERS:\n"
            "- If TYPE: CYCLIC → use *N(...) ring syntax\n"
            "- If RING-SIZE: 6 with lactone → *6(...-O-...) with =(-[:90]O) for carbonyl\n"
            "- Count substituents on each carbon:\n"
            "  * 4 substituents → bare C: -C(-[:90]SUB1)(-[:270]SUB2)(-[:0]SUB3)\n"
            "  * 2-3 substituents → CH or CH2: -CH(-[:90]SUB1)(-[:270]SUB2)\n"
            "- C6H5 → *6(-=-=(-)=-) (ONE ring, don't break it!)\n"
            "- CH3 → CH_3 (keep together, don't split into C-H_3)\n"
            "- C6H5CH2 → *6(-=-=(-)=-)-CH_2\n"
            "- Triple bond → HC~C or ~\n"
            "- CH2CH3 → -CH_2-CH_3\n\n"
            "Convert to ChemFig. Output ONLY: \\chemfig{{...}}"
        )
    )

    return [system_msg, user_msg]


def extract_description(response):
    print(f"[STAGE 1] [{elapsed(start_time)}] ✓ Description received")
    return {"description": response.content.strip()}


# =========================================================
# STAGE 2 — DESCRIPTION → CHEMFIG
# =========================================================
# // ...existing code...

# def build_chemfig_messages(inputs: Dict[str, Any]):
#     print(f"[STAGE 2] [{elapsed(start_time)}] Generating ChemFig...")
    
#     system_msg = SystemMessage(
#         content=(
#             "You are an expert in the LaTeX chemfig package.\n"
#             "Convert chemical structure descriptions into valid chemfig code.\n\n"
            
#             "=== BASIC SYNTAX ===\n"
#             "- Single bond: -\n"
#             "- Double bond: =\n"
#             "- Triple bond: ~\n"
#             "- Subscripts: use underscore (CH_3, H_2O, NH_2)\n"
#             "- Superscripts: use caret (O^-, N^+)\n"
#             "- Angles: [:0]=right, [:90]=up, [:180]=left, [:270]=down\n"
#             "- Branches: use parentheses ATOM(-[:angle]GROUP)\n"
#             "  Example: CH(-[:90]OH)(-[:270]CH_3) = CH with OH up and CH_3 down\n\n"
            
#             "=== BENZENE RINGS ===\n"
#             "When you see 'C6H5', 'Ph', or 'phenyl':\n"
#             "- Use: *6(-=-=(-)=-) for benzene ring\n"
#             "- This IS the complete phenyl group - don't write C_6H_5 again!\n"
#             "- Connect to chain: *6(-=-=(-)=-)-CHAIN\n"
#             "- With substituent on ring: *6(-=-=(-R)-=)\n"
            
#             "Examples:\n"
#             "- Benzene: *6(-=-=(-)=-) or *6(-=-=-=)\n"
#             "- Toluene: *6(-=-=(-CH_3)-=)\n"
#             "- Phenol: *6(-=-=(-OH)-=)\n"
#             "- Aniline: *6(-=-=(-NH_2)-=)\n\n"
            
#             "=== COMPLETE EXAMPLES ===\n"
#             "1. Phenylethanol (C6H5-CH(OH)-CH3):\n"
#             "   \\chemfig{*6(-=-=(-)=-)-CH(-[:90]OH)-CH_3}\n\n"
            
#             "2. Phenylpropanol (C6H5-CH(OH)-CH2-CH3):\n"
#             "   \\chemfig{*6(-=-=(-)=-)-CH(-[:90]OH)-CH_2-CH_3}\n\n"
            
#             "3. Propyne with alcohol (HC≡C-CH(OH)-R):\n"
#             "   \\chemfig{HC~C(-[:90]OH)(-[:270]R)}\n\n"
            
#             "=== CRITICAL RULES ===\n"
#             "1. Show carbons explicitly when they have branches\n"
#             "2. *6(-=-=(-)=-) already represents C6H5 - never add C_6H_5 text to it\n"
#             "3. For branches, use: CARBON(-[:90]GROUP1)(-[:270]GROUP2)\n"
#             "4. Output ONLY \\chemfig{...} with NO explanations\n"
#             "5. Ensure all parentheses and braces are balanced"
#         )
#     )

#     user_msg = HumanMessage(
#         content=(
#             f"STRUCTURE DESCRIPTION:\n{inputs['description']}\n\n"
#             "Convert this to ChemFig code.\n"
#             "Key reminders:\n"
#             "- C6H5/phenyl = *6(-=-=(-)=-) (this IS the ring, don't add C_6H_5)\n"
#             "- Show CH explicitly when it has branches: CH(-[:90]OH)\n"
#             "- Use subscripts with underscore: CH_3, CH_2, NH_2\n\n"
#             "Output ONLY the \\chemfig{...} command."
#         )
#     )

#     return [system_msg, user_msg]

# /// only benzyne part working underneath 

# def build_chemfig_messages(inputs: Dict[str, Any]):
#     print(f"[STAGE 2] [{elapsed(start_time)}] Generating ChemFig...")
    
#     system_msg = SystemMessage(
#         content=(
#             "You are a ChemFig expert. Convert descriptions to valid LaTeX chemfig code.\n\n"
            
#             "=== BENZENE/PHENYL (C6H5) ===\n"
#             "C6H5 or phenyl = *6(-=-=(-)=-)\n"
#             "This *6(-=-=(-)=-) IS the complete phenyl - don't add another ring!\n\n"
            
#             "=== STRUCTURE TEMPLATES ===\n"
#             "For: C6H5-CH(OH)-CH2-CH3\n"
#             "Code: \\chemfig{*6(-=-=(-)=-)-CH(-[:90]OH)-CH_2-CH_3}\n"
#             "Explanation:\n"
#             "  *6(-=-=(-)=-) = phenyl ring\n"
#             "  -CH(-[:90]OH) = CH with OH branch\n"
#             "  -CH_2-CH_3 = ethyl group\n\n"
            
#             "For: HC≡C-CH(OH)-R\n"
#             "Code: \\chemfig{HC~C(-[:90]OH)(-[:270]R)}\n\n"
            
#             "=== CRITICAL RULES ===\n"
#             "1. Use subscripts: CH_3, CH_2, NH_2\n"
#             "2. Show CH explicitly when it has branches\n"
#             "3. *6(-=-=(-)=-) IS the phenyl - never add C_6H_5 text\n"
#             "4. Each C6H5 substituent = ONE *6(...) ring only\n"
#             "5. Output format: \\chemfig{...} with NO extra text"
#         )
#     )

#     user_msg = HumanMessage(
#         content=(
#             f"DESCRIPTION:\n{inputs['description']}\n\n"
#             "RULES:\n"
#             "- If you see ONE C6H5 mentioned, use exactly ONE *6(-=-=(-)=-)\n"
#             "- Don't duplicate the phenyl ring\n"
#             "- Show CH when it has branches\n\n"
#             "Output ONLY: \\chemfig{...}"
#         )
#     )

#     return [system_msg, user_msg]
# // ...existing code...

def extract_chemfig(response):
    print(f"[STAGE 2] [{elapsed(start_time)}] ✓ ChemFig generated")
    return response.content.strip()


# =========================================================
# PIPELINE
# =========================================================

def build_chain():
    vision_llm = get_vision_model()
    text_llm = get_text_model()

    stage1 = RunnableLambda(vision_step)


    stage2 = (
        RunnableLambda(build_chemfig_messages)
        | text_llm
        | RunnableLambda(extract_chemfig)
    )

    return stage1 | stage2


# =========================================================
# CLI
# =========================================================

def main():
    global start_time
    start_time = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--image", required=True, help="Path to chemical structure image")
    args = parser.parse_args()

    print("=" * 60)
    print("CHEMICAL IMAGE → CHEMFIG (LOCAL OLLAMA)")
    print("=" * 60)

    chain = build_chain()

    result = chain.invoke({"image_path": args.image})

    print("\n" + "=" * 60)
    print("FINAL CHEMFIG CODE")
    print("=" * 60)
    print(result)
    print("=" * 60)
    print(f"[DONE] Total time: {elapsed(start_time)}")


if __name__ == "__main__":
    main()

