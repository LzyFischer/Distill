import sys
from pathlib import Path
from unittest import mock
import asyncio
import random
import json

import cot_pipeline
import prompt_gen

class DummyModel:
    pass


async def fake_batch(prompt, model):
    outs = []
    p = prompt
    if "\\boxed" in p:
        outs.append("… therefore the answer is \\boxed{64}")
    elif "best answer is" in p.lower():
        outs.append("The best answer is A")
    elif "True, False, or Neither" in p:
        outs.append("Final answer: True.")
    elif "Yes or No" in p:
        outs.append("No.")
    else:
        outs.append("Placeholder.")
        
    return outs[0]

def offline_main(data_root="."):
    with  mock.patch.object(prompt_gen, "batch_call_gemini_api", fake_batch):

        argv_backup = sys.argv[:]
        sys.argv = ["prompt_gen.py", "--root", data_root, "--n", "3"]

        try:
            prompt_gen.main()
        finally:
            sys.argv = argv_backup


if __name__ == "__main__":
    offline_main("./data/")
