import argparse
import base64
import os
from typing import Dict, Any

from dotenv import load_dotenv

from langchain_core.runnables import RunnableSequence, RunnableLambda
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI



load_dotenv()


def get_vision_model() -> ChatGoogleGenerativeAI:
    model_name = os.getenv("VISION_MODEL", "gemini-2.5-flash-lite")
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.0,
    )


def get_text_model() -> ChatGoogleGenerativeAI:
    model_name = os.getenv("TEXT_MODEL", "gemini-2.5-flash-lite")
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.0,
    )



def encode_image_as_data_url(image_path: str) -> str:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    ext = os.path.splitext(image_path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        mime_type = "image/jpeg"
    elif ext in [".png"]:
        mime_type = "image/png"
    else:
        mime_type = "image/png"

    with open(image_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"



def build_vision_messages(inputs: Dict[str, Any]) -> Any:

    image_path = inputs["image_path"]
    data_url = encode_image_as_data_url(image_path)

    system_msg = SystemMessage(
        content=(
            "You are an expert chemist and LaTeX assistant.\n"
            "You will be shown an image of a chemical structure.\n"
            "Your task is to describe the molecule using the following STRICT template:\n\n"
            "MOLECULE DESCRIPTION\n"
            "Atoms:\n"
            "- <atom_id>: <element/label>\n"
            "- ...\n"
            "Bonds:\n"
            "- <atom_id> <bond_type> <atom_id> [branch/angle info if visible]\n"
            "- ...\n"
            "Rings:\n"
            "- Describe each ring (size, aromatic or not, which atoms are part of it)\n"
            "Stereochemistry:\n"
            "- Describe wedge/dash bonds and any chiral centers\n"
            "Layout:\n"
            "- Describe overall geometry (linear, branched, ring + substituents, etc.)\n\n"
            "Do NOT attempt to output LaTeX or chemfig code in this step.\n"
            "Only output the description in this template."
        )
    )

    human_msg = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Look at this chemical structure image and describe the molecule "
                    "using the requested template."
                ),
            },
            {
                "type": "image_url",
                "image_url": data_url,
            },
        ]
    )

    return [system_msg, human_msg]


def extract_description(llm_output: Any) -> Dict[str, str]:

    description_text = getattr(llm_output, "text", None) or str(llm_output.content)
    return {"description": description_text}



def build_chemfig_messages(inputs: Dict[str, Any]) -> Any:
    description = inputs["description"]

    system_msg = SystemMessage(
        content=(
            "You are an expert in the LaTeX chemfig package.\n"
            "Your task is to convert a structured description of a molecule "
            "into ONE line of valid chemfig code.\n\n"
            "Requirements:\n"
            "- Output MUST be exactly one LaTeX command starting with "
            "  \\chemfig{ and ending with }.\n"
            "- Do NOT include any extra text, comments, or explanations.\n"
            "- Use correct chemfig bond symbols:\n"
            "    - Single: -\n"
            "    - Double: =\n"
            "    - Triple: ~\n"
            "    - Stereochemistry: >, <, >:, <:\n"
            "- Use angles like [1]...[7] (multiples of 45°) or [:0], [:60], [:120], etc.\n"
            "- Use parentheses (...) to indicate branches.\n"
            "- Use *n(...) notation for rings if appropriate.\n"
            "- Ensure parentheses and braces are balanced and syntax is valid."
        )
    )

    user_msg = HumanMessage(
        content=(
            "Here is the structured description of the molecule:\n\n"
            f"{description}\n\n"
            "Now output ONLY the chemfig code."
        )
    )

    return [system_msg, user_msg]


def extract_chemfig(llm_output: Any) -> str:
    full_text = getattr(llm_output, "text", None) or str(llm_output.content)
    full_text = full_text.strip()

    for line in full_text.splitlines():
        striped = line.strip()
        if striped.startswith("\\chemfig"):
            return striped

    return full_text



def build_two_stage_chain() -> RunnableSequence:
    vision_llm = get_vision_model()
    text_llm = get_text_model()

    stage1 = (
        RunnableLambda(build_vision_messages)
        | vision_llm
        | RunnableLambda(extract_description)
    )

    stage2 = (
        RunnableLambda(build_chemfig_messages)
        | text_llm
        | RunnableLambda(extract_chemfig)
    )

    return RunnableSequence(stage1, stage2)




def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Two-stage Image -> Description -> Chemfig pipeline "
            "using LangChain + Google Gemini."
        )
    )
    parser.add_argument(
        "--image",
        "-i",
        required=True,
        help="Path to the input chemical structure image (PNG/JPEG, etc.).",
    )
    args = parser.parse_args()

    image_path = args.image

    # Basic sanity checks
    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "GOOGLE_API_KEY not found. "
            "Please set it in your environment or .env file."
        )

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    chain = build_two_stage_chain()

    print(f"[INFO] Running Gemini pipeline on image: {image_path}")
    chemfig_code = chain.invoke({"image_path": image_path})

    print("\n===== FINAL CHEMFIG CODE =====")
    print(chemfig_code)
    print("================================")


if __name__ == "__main__":
    main()