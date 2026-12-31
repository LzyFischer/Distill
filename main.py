import os, json, random, re, copy, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers import RobertaConfig, RobertaModel, RobertaTokenizer
from peft import get_peft_model, LoraConfig, TaskType
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
from datetime import datetime, timedelta
import bitsandbytes
import torch.distributed as dist
from math_utils import is_math_correct, parse_math_boxed, parse_boxed
from utils import get_number_choice, get_alphabet_choice, get_true_false, get_yes_no, extract_answer_anli
import wandb
import pdb

import argparse, pathlib

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task",      type=str, required=True,
                   choices=["gsm8k", "math", "arc_challenge", "anli",
                            "commonsense_qa", "date", "strategy_qa", "table_mwp"],
                   help="folder name under ./data")
    p.add_argument("--model1",    type=str, default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--model2",    type=str, default="google/gemma-7b-it")
    p.add_argument("--epochs",    type=int, default=10)
    p.add_argument("--bs",        type=int, default=2)
    p.add_argument("--max_len",   type=int, default=768)
    p.add_argument("--eval_bs",   type=int, default=8)
    p.add_argument("--eval_max_len", type=int, default=1024)
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--lr_s1",     type=float, default=2e-4)
    p.add_argument("--lr_s2",     type=float, default=2e-4)
    p.add_argument("--lr_misc",   type=float, default=1e-4)
    p.add_argument("--outdir",    type=str, default="runs")
    p.add_argument("--use_kl", type=str2bool, default=True)
    p.add_argument("--is_router", type=str2bool, default=True)
    p.add_argument("--is_quality", type=str2bool, default=True)
    p.add_argument("--sample_size", type=float, default=1.0)
    p.add_argument("--is_sft", type=str2bool, default=False)
    p.add_argument("--freeze_s1",  type=str2bool, default=False,
                   help="If true, keep *all* params of student-1 frozen.")
    p.add_argument("--freeze_s2",  type=str2bool, default=False,
                   help="If true, keep *all* params of student-2 frozen.")
    p.add_argument("--log_routes", type=str2bool, default=False,
                   help="Write per-path routing decisions for calc_posrate.py.")
    return p.parse_args()

args = parse_args()

if args.is_sft:
    args.use_kl = False
    args.is_router = False
root         = pathlib.Path("data_") / args.task
DATA_PATH    = root / "train" / "cot_response.correct.jsonl"
ALL_PATH     = root / "train" / "cot_response.enriched.jsonl"
if not args.is_quality:
    DATA_PATH = ALL_PATH
if args.is_sft:
    DATA_PATH = root / "train" / "cot_response.correct.jsonl"
DEV_PATH     = root / "train" / "test_cot_distill.jsonl"
TEST_PATH    = root / "test"  / "cot_response.enriched.jsonl"
MODEL_1      = args.model1
MODEL_2      = args.model2
NUM_EPOCHS   = args.epochs
BATCH_SIZE   = args.bs
EVAL_BATCH_SIZE = args.eval_bs
MAX_LEN      = args.max_len
EVAL_MAX_LEN = args.eval_max_len
PROJECT      = f"multi‑student‑{args.task}"
ENCODER = "FacebookAI/roberta-base"
LR_S1   = args.lr_s1
LR_S2   = args.lr_s2
LR_MISC = args.lr_misc

alpha           = 0.5
temperature     = 1.0
kl_weight       = 0.1
reg_weight      = 0.01
USE_KL_DISTILLATION = args.use_kl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ddp_kwargs = DistributedDataParallelKwargs(
    find_unused_parameters=True,
    gradient_as_bucket_view=True
)
pg_kwargs  = InitProcessGroupKwargs(timeout=timedelta(1800))
accelerator = Accelerator(kwargs_handlers=[ddp_kwargs, pg_kwargs])
print("local rank =", accelerator.local_process_index, "device =", accelerator.device)

automatic_wandb_config = dict(
    model_1=MODEL_1, model_2=MODEL_2, 
    lr_s1=LR_S1, lr_s2=LR_S2,
    encoder=ENCODER, batch_size=BATCH_SIZE,
    eval_bs=EVAL_BATCH_SIZE, num_epochs=NUM_EPOCHS,
    kl_weight=kl_weight, alpha=alpha,
    temperature=temperature, use_kl=USE_KL_DISTILLATION,
    reg_weight=reg_weight, is_router=args.is_router,
    is_quality=args.is_quality, sample_size=args.sample_size,
    is_sft=args.is_sft, max_len=MAX_LEN
)
if accelerator.is_main_process:
    wandb.init(project=PROJECT,
             name=f"{MODEL_1}_{MODEL_2}_{datetime.now().strftime('%Y%m%d-%H%M%S')}",
             config=automatic_wandb_config,
    )

def load_data(file_path, sample_size=1.0):
    data = []
    with open(file_path, 'r') as file:
        for line in file:
            try:
                json_object = json.loads(line)
                data.append(json_object)
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON line: {line.strip()}")
    data = data[:int(len(data) * sample_size)]
    return data

class CotDataset(Dataset):
    def __init__(self, data, tok, tok_1, tok_2, prompt_type=None):
        self.data, self.tok, self.tok_1, self.tok_2 = data, tok, tok_1, tok_2
        self.prompt_type = prompt_type or {}
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        d = self.data[idx]
        
        if args.is_sft:
            ins = [d['prompt'], d['prompt']]
            cots = [d['gold_answer'], d['gold_answer']]
        else:
            ins = d["prompts"]
            cots = d['responses']

        ids = []
        attn = []
        ids_1 = []
        attn_1 = []
        label_1 = []
        ids_2 = []
        attn_2 = []
        label_2 = []
        rand_indices = random.sample(range(len(cots)), len(cots))
        if len(rand_indices) < 2:
            rand_indices = [0, 0]
        for i in range(2):
            try:
                selected_cot = cots[rand_indices[i]]
            except:
                pdb.set_trace()
            selected_ins = ins[rand_indices[i]]
            selected_prompt = self.tok(selected_ins, return_tensors="pt", padding="max_length",
                                      truncation=True, max_length=512)
            L = selected_prompt["attention_mask"].sum()
            full = (self.tok(selected_ins + selected_cot, return_tensors="pt", padding="max_length",
                            truncation=True, max_length=512))
            full_1 = (self.tok_1(selected_ins + selected_cot, return_tensors="pt", padding="max_length",
                                truncation=True, max_length=MAX_LEN))
            full_2 = (self.tok_2(selected_ins + selected_cot, return_tensors="pt", padding="max_length",
                                truncation=True, max_length=MAX_LEN))
            
            ids.append(full["input_ids"].squeeze(0))
            attn.append(full["attention_mask"].squeeze(0))
            ids_1.append(full_1["input_ids"].squeeze(0))
            attn_1.append(full_1["attention_mask"].squeeze(0))
            ids_2.append(full_2["input_ids"].squeeze(0))
            attn_2.append(full_2["attention_mask"].squeeze(0))
            label_1.append(ids_1[i].clone())    
            label_1[i][:L] = -100
            label_1[i][attn_1[i]==0] = -100
            label_2.append(ids_2[i].clone())
            label_2[i][:L] = -100
            label_2[i][attn_2[i]==0] = -100

        cot_type = torch.tensor([self.prompt_type.get(ins[j], -1) for j in rand_indices[:2]])
        return ids, attn, label_1, ids_1, attn_1, label_2, ids_2, attn_2, cot_type

def collate(batch):
    ids, attn, lbl_1, ids_1, attn_1, lbl_2, ids_2, attn_2, cot_type = zip(*batch)
    return dict(
        input_ids     = torch.stack([torch.stack(ids) for ids in zip(*ids)]),
        attention_mask = torch.stack([torch.stack(attn) for attn in zip(*attn)]),
        input_ids_1 = torch.stack([torch.stack(ids_1) for ids_1 in zip(*ids_1)]),
        attention_mask_1 = torch.stack([torch.stack(attn_1) for attn_1 in zip(*attn_1)]),
        input_ids_2 = torch.stack([torch.stack(ids_2) for ids_2 in zip(*ids_2)]),
        attention_mask_2 = torch.stack([torch.stack(attn_2) for attn_2 in zip(*attn_2)]),
        labels_1 = torch.stack([torch.stack(lbl_1ins) for lbl_1ins in zip(*lbl_1)]),
        labels_2 = torch.stack([torch.stack(lbl_2ins) for lbl_2ins in zip(*lbl_2)]),
        cot_type = torch.stack(cot_type),          # [B,2]
    )


print("Loading tokenizer & frozen backbone …")
tokenizer_1 = AutoTokenizer.from_pretrained(MODEL_1)
tokenizer_1.pad_token = tokenizer_1.eos_token
tokenizer_2 = AutoTokenizer.from_pretrained(MODEL_2)
tokenizer_2.pad_token = tokenizer_2.eos_token
tokenizer = RobertaTokenizer.from_pretrained("FacebookAI/roberta-base")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

model_1 = AutoModelForCausalLM.from_pretrained(
    MODEL_1,
    quantization_config=bnb_config,
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
for p in model_1.parameters(): p.requires_grad = False
model_1.eval()

model_2 = AutoModelForCausalLM.from_pretrained(
    MODEL_2,
    quantization_config=bnb_config,
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
for p in model_2.parameters(): p.requires_grad = False
model_2.eval()

encoder_backbone = RobertaModel.from_pretrained(
    ENCODER,
    torch_dtype=torch.float16,
    trust_remote_code=True,
)

for p in encoder_backbone.parameters():
    p.requires_grad = False
encoder_backbone.eval().to(DEVICE)


class CotEncoder(nn.Module):
    def __init__(self, backbone, pool="mean"):
        super().__init__()
        self.backbone, self.pool = backbone, pool
    @torch.no_grad()
    def forward(self, input_ids, attention_mask):
        h = self.backbone(
            input_ids     = input_ids,
            attention_mask= attention_mask,
            output_hidden_states=True,
            return_dict=True
        ).last_hidden_state

        if self.pool == "mean":
            num = (h * attention_mask.unsqueeze(-1)).sum(1)
            den = attention_mask.sum(1, keepdim=True)
            return (num / den).float()
        return h[:,0].float()

class Router(nn.Module):
    def __init__(self, d_model, tau=1.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Linear(d_model//2, 4)          # (assign, skip) logits for each of 2 students
        )
        self.tau = tau
    def forward(self, h):
        logits = self.mlp(h).view(-1, 2, 2)
        return F.gumbel_softmax(logits, tau=self.tau, hard=True)[..., 0]   # [B,2], each 0/1

class HiddenProjector(nn.Module):
    def __init__(self, in_dim, out_dim=1024):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False, dtype=torch.float16)
    def forward(self, h):
        return self.proj(h)

class WeightLearner(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.Linear(d_model, 1, bias=False, dtype=torch.float16)
    def forward(self, h):
        h = h.half()
        return torch.sigmoid(self.fc(h)).squeeze(-1)

def per_sample_ce(logits, labels):
    labels = labels[:, 1:]
    loss = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels,
                           reduction="none", ignore_index=-100)
    return loss.sum(1) / labels.ne(-100).sum(1).clamp_min(1)          # [B]

def make_student(backbone):
    cfg   = LoraConfig(
        r=8, lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none", task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(backbone, cfg)
    model.print_trainable_parameters()
    return model

print("Building two LoRA students …")
student1, student2 = make_student(model_1), make_student(model_2)

if args.freeze_s1:
    for p in student1.parameters(): p.requires_grad = False
    print("✓ student-1 frozen (no trainable params)")
if args.freeze_s2:
    for p in student2.parameters(): p.requires_grad = False
    print("✓ student-2 frozen (no trainable params)")


encoder     = CotEncoder(encoder_backbone)
router      = Router(encoder_backbone.config.hidden_size)
weight_net  = WeightLearner(student1.model.config.hidden_size)
proj1 = HiddenProjector(student1.model.config.hidden_size, student1.model.config.hidden_size).to(DEVICE)
proj2 = HiddenProjector(student2.model.config.hidden_size, student1.model.config.hidden_size).to(DEVICE)


# Filtering renumbers the paths, so recover each prompt's original template index.
prompt_type = {}
if args.log_routes:
    prompt_type = {p: j for d in load_data(ALL_PATH) for j, p in enumerate(d["prompts"])}
train_set = CotDataset(load_data(DATA_PATH, sample_size=args.sample_size), tokenizer, tokenizer_1, tokenizer_2, prompt_type)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                          shuffle=True, collate_fn=collate)

opt_groups = [
    {
        "params": [p for p in student1.parameters() if p.requires_grad],
        "lr": LR_S1
    },
    {
        "params": [p for p in student2.parameters() if p.requires_grad],
        "lr": LR_S2
    },
    {
        "params": list(router.parameters()) + list(weight_net.parameters()),
        "lr": LR_MISC,
        "weight_decay": 0.0
    },
]
optimizer = bitsandbytes.optim.Adam8bit(opt_groups, betas=(0.9, 0.95))

D = proj1.proj.out_features
(student1, student2, proj1, proj2,
router, weight_net, optimizer, train_loader) = accelerator.prepare(
    student1, student2, proj1, proj2,
    router, weight_net, optimizer, train_loader
)

encoder = encoder.to(accelerator.device)

DEVICE = accelerator.device
step = 0
route_dir = pathlib.Path(args.outdir) / args.task
if args.log_routes and accelerator.is_main_process:
    route_dir.mkdir(parents=True, exist_ok=True)

for epoch in range(1, NUM_EPOCHS + 1):
    if args.log_routes and accelerator.is_main_process:
        (route_dir / f"router_logs_epoch{epoch}.jsonl").write_text("")
    prog = tqdm(train_loader, disable=not accelerator.is_main_process,
                desc=f"Epoch {epoch}", dynamic_ncols=True)

    for batch in prog:
        step += 1
        B, T = batch["input_ids_1"].shape[1:]
        
        batch = {k: v.to(DEVICE) for k, v in batch.items()}

        enc_ids1, enc_mask1 = batch["input_ids"][0], batch["attention_mask"][0]
        enc_ids2, enc_mask2 = batch["input_ids"][1], batch["attention_mask"][1]

        h1 = encoder(enc_ids1, enc_mask1)
        h2 = encoder(enc_ids2, enc_mask2)

        gate1 = router(h1)
        gate2 = router(h2)
        if not args.is_router:                      # w/o Route: every path goes to both students
            gate1, gate2 = torch.ones_like(gate1), torch.ones_like(gate2)

        if dist.is_initialized():
            dist.broadcast(gate1, src=0)
            dist.broadcast(gate2, src=0)

        optimizer.zero_grad()

        h1_full = torch.zeros(B, T, D, dtype=torch.float16, device=DEVICE)
        h2_full = torch.zeros_like(h1_full)

        out1_path0 = student1(
            input_ids=batch["input_ids_1"][0],
            attention_mask=batch["attention_mask_1"][0],
            labels=batch["labels_1"][0],
            output_hidden_states=True
        )
        hid_1_path0 = proj1(out1_path0.hidden_states[-1])
        loss1_path0 = per_sample_ce(out1_path0.logits, batch["labels_1"][0])

        out1_path1 = student1(
            input_ids=batch["input_ids_1"][1],
            attention_mask=batch["attention_mask_1"][1],
            labels=batch["labels_1"][1],
            output_hidden_states=True
        )
        hid_1_path1 = proj1(out1_path1.hidden_states[-1])
        loss1_path1 = per_sample_ce(out1_path1.logits, batch["labels_1"][1])

        out2_path0 = student2(
            input_ids=batch["input_ids_2"][0],
            attention_mask=batch["attention_mask_2"][0],
            labels=batch["labels_2"][0],
            output_hidden_states=True
        )
        hid_2_path0 = proj2(out2_path0.hidden_states[-1])
        loss2_path0 = per_sample_ce(out2_path0.logits, batch["labels_2"][0])

        out2_path1 = student2(
            input_ids=batch["input_ids_2"][1],
            attention_mask=batch["attention_mask_2"][1],
            labels=batch["labels_2"][1],
            output_hidden_states=True
        )
        hid_2_path1 = proj2(out2_path1.hidden_states[-1])
        loss2_path1 = per_sample_ce(out2_path1.logits, batch["labels_2"][1])

        ce1_path0 = (loss1_path0 * gate1[:, 0]).mean()
        ce1_path1 = (loss1_path1 * gate2[:, 0]).mean()
        ce1 = ce1_path0 + ce1_path1

        ce2_path0 = (loss2_path0 * gate1[:, 1]).mean()
        ce2_path1 = (loss2_path1 * gate2[:, 1]).mean()
        ce2 = ce2_path0 + ce2_path1

        h1_full_path0 = hid_1_path0 * gate1[:, 0].view(B, 1, 1)
        h2_full_path0 = hid_2_path0 * gate1[:, 1].view(B, 1, 1)
        
        h1_full_path1 = hid_1_path1 * gate2[:, 0].view(B, 1, 1)
        h2_full_path1 = hid_2_path1 * gate2[:, 1].view(B, 1, 1)

        h1_full = (h1_full_path0 + h1_full_path1) / 2
        h2_full = (h2_full_path0 + h2_full_path1) / 2

        tok_mask = (batch["labels_1"][0] != -100).unsqueeze(-1)
        w_1 = weight_net(h1_full).unsqueeze(-1)
        w_2 = weight_net(h2_full).unsqueeze(-1)
        we = torch.softmax(torch.cat([w_1, w_2], dim=-1), dim=-1)

        logits_ens = (we[..., [0]].expand(h1_full.shape) * h1_full + 
                     we[..., [1]].expand(h2_full.shape) * h2_full).detach()

        # An unassigned path costs nothing, so the router would learn to assign nothing.
        # Compare each path with the student's mean loss instead. This only changes the
        # router's gradient, not the loss value or the students' gradients.
        base1 = torch.stack([loss1_path0, loss1_path1]).detach().mean()
        base2 = torch.stack([loss2_path0, loss2_path1]).detach().mean()
        balance = base1 * (gate1[:, 0] + gate2[:, 0]).mean() + base2 * (gate1[:, 1] + gate2[:, 1]).mean()

        a = torch.cat([gate1, gate2], dim=1).mean(1)      # average assignment per question
        neg_entropy = (a * (a + 1e-6).log() + (1 - a) * (1 - a + 1e-6).log()).mean()

        if USE_KL_DISTILLATION:
            kl1 = F.mse_loss(h1_full, logits_ens)
            kl2 = F.mse_loss(h2_full, logits_ens)
            loss = ce1 + ce2 + kl_weight * (kl1 + kl2) + reg_weight * neg_entropy - (balance - balance.detach())
        else:
            kl1 = kl2 = torch.tensor(0., device=DEVICE)
            loss = ce1 + ce2 + reg_weight * neg_entropy - (balance - balance.detach())

        if args.log_routes and accelerator.is_main_process:
            with open(route_dir / f"router_logs_epoch{epoch}.jsonl", "a") as f:
                for t, r1, r2 in zip(batch["cot_type"].tolist(), gate1.int().tolist(), gate2.int().tolist()):
                    f.write(json.dumps({"cot_idx_0": t[0], "route_0": r1, "cot_idx_1": t[1], "route_1": r2}) + "\n")

        accelerator.backward(loss)
        optimizer.step()

        if accelerator.is_main_process:
            wandb.log({
                "loss": loss.item(), "CE1": ce1.item(),
                "CE2": ce2.item(), "KL": (kl1 + kl2).item(),
                "epoch": epoch, "step": step
            })

        prog.set_postfix(
            loss=f"{loss.item():.4f}",
            CE1=f"{ce1.item():.3f}",
            CE2=f"{ce2.item():.3f}",
            KL=f"{(kl1+kl2).item():.3f}"
        )


print("✓ Training done")

_GOLD_MAP = {
    "entailment":    "true",
    "neutral":       "neither",
    "contradiction": "false",
}

def convert_gold(label: str) -> str:
    try:
        return _GOLD_MAP[label.strip().lower()]
    except KeyError as e:
        raise ValueError(f"Unknown gold label: {label!r}") from e

def extract_pred(dataset: str, text: str):
    if not text:
        return "N/A"
    if dataset in {"commonsense_qa", "arc_challenge", "date",}:
        return get_alphabet_choice(text).upper()
    if dataset == "anli":
        return extract_answer_anli(text)
    if dataset == "strategy_qa":
        return get_yes_no(text)
    if dataset in {"math", "gsm8k", "table_mwp"}:
        return parse_math_boxed(text)
    return "N/A"

def evaluate_pred(dataset: str, pred: str, gold: str) -> bool:
    if dataset in {"math", "gsm8k", "table_mwp"}:
        return is_math_correct(pred, gold)
    return pred == gold

class PromptDataset(Dataset):
    def __init__(self, path):
        self.data = load_data(path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        return d["prompt"], d["gold_answer"]


def _calc_seq_logprobs(scores, seq, start_idx: int) -> torch.Tensor:
    L, B = len(scores), seq.size(0)
    lp = torch.zeros(B, device=scores[0].device, dtype=torch.float32)
    for t in range(L):
        step_lp = scores[t].log_softmax(-1)
        tok = seq[:, start_idx + t]
        lp += step_lp.gather(1, tok.unsqueeze(1)).squeeze(1)
    return lp


@torch.no_grad()
def evaluate_dual_loader(
    model1, tokenizer1,
    model2, tokenizer2,
    dataloader: DataLoader,
    dataset_name: str,
    max_gen_tokens: int = 128,
):
    model1.eval(); model2.eval()

    total = 0
    correct_s1 = 0
    correct_s2 = 0
    correct_ensemble = 0

    for prompts, golds in tqdm(dataloader, desc="Eval-dual", dynamic_ncols=True):

        enc1 = tokenizer1(list(prompts), return_tensors="pt", padding=True).to(DEVICE)
        enc2 = tokenizer2(list(prompts), return_tensors="pt", padding=True).to(DEVICE)

        p_len1 = enc1.attention_mask.sum(-1)
        p_len2 = enc2.attention_mask.sum(-1)

        out1 = model1.generate(
            **enc1,
            max_new_tokens=max_gen_tokens,
            do_sample=False,
            pad_token_id=tokenizer1.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        out2 = model2.generate(
            **enc2,
            max_new_tokens=max_gen_tokens,
            do_sample=False,
            pad_token_id=tokenizer2.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

        txt1 = tokenizer1.batch_decode(out1.sequences, skip_special_tokens=True)
        txt2 = tokenizer2.batch_decode(out2.sequences, skip_special_tokens=True)

        if dataset_name.lower() == "anli":
            golds = [convert_gold(g) for g in golds]

        preds1 = [extract_pred(dataset_name, t) for t in txt1]
        preds2 = [extract_pred(dataset_name, t) for t in txt2]

        lp1 = _calc_seq_logprobs(out1.scores, out1.sequences, int(p_len1.min())).cpu()
        lp2 = _calc_seq_logprobs(out2.scores, out2.sequences, int(p_len2.min())).cpu()

        for p1, p2, g, l1, l2 in zip(preds1, preds2, golds, lp1, lp2):
            correct_s1 += int(evaluate_pred(dataset_name, p1, g))
            correct_s2 += int(evaluate_pred(dataset_name, p2, g))

            p_best = p1 if l1 >= l2 else p2
            correct_ensemble += int(evaluate_pred(dataset_name, p_best, g))

            total += 1

        wandb.log({
            "eval/acc_s1": correct_s1 / total,
            "eval/acc_s2": correct_s2 / total,
            "eval/acc_ensemble": correct_ensemble / total,
        })

        print
