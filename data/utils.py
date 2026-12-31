import re

import backoff
import google.api_core.exceptions as google_exceptions
from math_utils import is_math_correct
import ratelimit
import torch

class CastOutputToFloat(torch.nn.Sequential):

  def forward(self, x):
    return super().forward(x).to(torch.float32)


def get_number_choice(text):
  if not text:
    return "N/A"
  match = re.findall(r"answer is \((\d)\)", text)
  if match:
    return match[-1]
  else:
    match = re.findall(r"\((\d)\)", text)
    return match[-1] if match else "N/A"


def get_alphabet_choice(text):
  if not text:
    return "N/A"
  match = re.findall(r"answer\s+is\s+\(?([A-F])\)?", text)
  if match:
    return match[-1]
  else:
    match = re.findall(r"\(?([A-F])\)?", text)
    return match[-1] if match else "N/A"



def get_true_false(text):
  if not text:
    return "N/A"
  match = re.findall(r"(true|false)", text, re.IGNORECASE)
  return match[-1].lower() if match else "N/A"


def get_yes_no(text):
  if not text:
    return "N/A"
  match = re.findall(r"(yes|no)", text, re.IGNORECASE)
  return match[-1].lower() if match else "N/A"


def remove_backward_answer(text):
  pattern = r"The correct answer is \([A-Z]\)\."
  modified = re.sub(pattern, "", text).strip()
  return modified


def last_boxed_only_string(string):
  idx = string.rfind("\\boxed")
  if idx < 0:
    idx = string.rfind("\\fbox")
    if idx < 0:
      return string

  i = idx
  right_brace_idx = None
  num_left_braces_open = 0
  while i < len(string):
    if string[i] == "{":
      num_left_braces_open += 1
    if string[i] == "}":
      num_left_braces_open -= 1
      if num_left_braces_open == 0:
        right_brace_idx = i
        break
    i += 1

  if not right_brace_idx:
    retval = string
  else:
    retval = string[idx:right_brace_idx + 1]

  return retval


def floatify(num):
  try:
    num = float(num)
    return num
  except ValueError:
    return "N/A"


def evaluate(test_samples, pred_key="pred", is_math=False):
  num_correct = 0
  for i in test_samples:
    if is_math:
      if is_math_correct(i[pred_key], i["gold_answer"]):
        num_correct += 1
    else:
      if i[pred_key] == i["gold_answer"]:
        num_correct += 1
  acc = round(num_correct / len(test_samples), 4)
  return acc


_ANS_RE = re.compile(
    r"""
    answer            # literal “answer”  (case-insensitive)
    \s*[:\-]?\s*      # optional colon or dash
    ['"`\(]*\s*       # optional opening quote / parenthesis
    (?P<ans>true|false|neither)   # the token we want
    \s*['"`\)]*       # optional closing punctuation
    \s*\.?\s*         # optional period **and** trailing spaces
    """,
    re.IGNORECASE | re.VERBOSE,
)

def extract_answer_anli(text: str) -> str:
    m = _ANS_RE.search(text)
    return m.group("ans").lower() if m else "N/A"
