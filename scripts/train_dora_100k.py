import os
import sys
import time
import shutil

# --- FIXED PYTHON PATH ---
project_root = "/ari/users/eodubek/VLA_Project"
prismatic_parent = os.path.join(project_root, "code") 
libero_parent = os.path.join(project_root, "LIBERO")

sys.path.insert(0, prismatic_parent)                          
sys.path.insert(0, libero_parent)                             
sys.path.insert(0, os.path.join(libero_parent, "libero"))     

import torch
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image 
from transformers import AutoProcessor
from peft import LoraConfig, get_peft_model
from torch.utils.data import IterableDataset, DataLoader
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction

def print_academic_header(lora_config, targets, max_steps):
    print("\n" + "="*85)
    print("🎓 ITU DEEP LEARNING DoRA TRAINING REPORT - 2 TARGET TASKS 🎓")
    print("="*85)
    print(f"📋 Timestamp           : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🔄 Training Mode       : TWO-TASK WEIGHT-DECOMPOSED LoRA (DoRA)")
    print(f"⚡ Target Total Steps  : {max_steps}")
    print(f"🧮 Compute Device (GPU): {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("-"*85)
    print("🎯 TARGET ROBOTIC TASKS:")
    for idx, prompt in enumerate(targets, 1):
        print(f"  {idx}. '{prompt}'")
    print("="*85 + "\n")

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "openvla/openvla-7b"
output_dir = "/ari/users/eodubek/VLA_Project/checkpoints/openvla_dora_100ksteps"
os.makedirs(output_dir, exist_ok=True)

# 1. Load Processor and Base Model Cleanly
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
base_model = OpenVLAForActionPrediction.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
).to(device)

# 2. Configure DoRA
lora_config = LoraConfig(
    r=32,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    use_dora=True  
)
model = get_peft_model(base_model, lora_config)

# DoRA magnitude vektörlerini bfloat16'ya çek
for name, param in model.named_parameters():
    if "dora_magnitude" in name:
        param.data = param.data.to(torch.bfloat16)

# 🎯 TAM İSTEDİĞİN GİBİ ODAKLANDIĞIMIZ 2 ANA GÖREV AKTİF
target_prompts = [
    "put the bowl on the stove",
    "turn on the stove"
]

MAX_STEPS = 100000
print_academic_header(lora_config, target_prompts, MAX_STEPS)

# --- RLDS DATASET WITH INFINITE LOOP ---
rlds_data_path = "/ari/users/eodubek/VLA_Project/datasets/modified_libero_rlds/libero_goal_no_noops/1.0.0"

class RLDSActionDataset(IterableDataset):
    def __init__(self, data_path, prompts):
        self.data_path = data_path
        self.prompts = prompts
    def __iter__(self):
        builder = tfds.builder_from_directory(self.data_path)
        while True:
            raw_dataset = builder.as_dataset(split="train")
            for episode in raw_dataset:
                instruction = None
                for first_step in episode['steps'].take(1):
                    instruction = first_step['language_instruction'].numpy().decode('utf-8')
                if instruction in self.prompts:
                    for step in episode['steps']:
                        if 'image' in step['observation']: img = step['observation']['image'].numpy()
                        elif 'rgb_obs' in step['observation'] and 'frontview_image' in step['observation']['rgb_obs']:
                            img = step['observation']['rgb_obs']['frontview_image'].numpy()
                        else: continue
                        if img.dtype == np.float32 or img.dtype == np.float64:
                            if img.max() <= 1.0: img = (img * 255).astype(np.uint8)
                        
                        action = step['action'].numpy().astype(np.float32)
                        if action.shape[0] < 7:
                            padded_action = np.zeros(7, dtype=np.float32)
                            padded_action[:action.shape[0]] = action
                            action = padded_action
                        elif action.shape[0] > 7:
                            action = action[:7]
                            
                        yield {"image": img, "prompt": instruction, "action": action}

dataset = RLDSActionDataset(rlds_data_path, target_prompts)
dataloader = DataLoader(dataset, batch_size=2)

unnorm_key = "fractal20220817_data"
action_norm_stats = base_model.get_action_stats(unnorm_key)
action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
bin_centers = base_model.bin_centers
vocab_size = base_model.vocab_size

# --- OPTIMIZATION LOOP ---
lr_rate = 2e-5
optimizer = torch.optim.AdamW(model.parameters(), lr=lr_rate, weight_decay=0.01)
step_count = 0 
saved_checkpoints = [] 

print(f"🔥 Infinite Tokenized DoRA Cross-Entropy Pipeline Activated. 2-Task focus mode.")
start_time = time.time()
model.train()

while step_count < MAX_STEPS:
    for batch in dataloader:
        if step_count >= MAX_STEPS: break
            
        optimizer.zero_grad()
        images = [Image.fromarray(img) for img in batch["image"].numpy()]
        prompts = batch["prompt"]
        raw_actions = batch["action"].numpy()
        
        normalized_actions = (raw_actions - action_low) / (0.5 * (action_high - action_low)) - 1.0
        normalized_actions = np.clip(normalized_actions, -1.0, 1.0)
        
        discretized_actions = np.zeros_like(normalized_actions, dtype=np.int64)
        for b_idx in range(normalized_actions.shape[0]):
            for a_dim in range(7):
                discretized_actions[b_idx, a_dim] = np.argmin(np.abs(bin_centers - normalized_actions[b_idx, a_dim]))
                
        target_action_token_ids = vocab_size - discretized_actions
        
        inputs = processor(text=prompts, images=images, padding=True, truncation=True, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]
        seq_len = input_ids.shape[1]
        
        hf_labels = torch.full_like(input_ids, -100)
        
        for batch_idx in range(input_ids.shape[0]):
            safe_dim = min(7, seq_len)
            action_tokens_tensor = torch.tensor(target_action_token_ids[batch_idx, :safe_dim], dtype=torch.long, device=device)
            hf_labels[batch_idx, -safe_dim:] = action_tokens_tensor
            
        outputs = model(
            input_ids=input_ids, 
            pixel_values=inputs["pixel_values"].to(dtype=torch.bfloat16), 
            labels=hf_labels
        )
        
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
        step_count += 1
        
        if step_count % 10 == 0:
            elapsed = time.time() - start_time
            steps_per_sec = step_count / elapsed if elapsed > 0 else 0
            vram_used = torch.cuda.memory_allocated(0) / (1024 ** 3) if torch.cuda.is_available() else 0
            print(f"📊 [Step {step_count:06d}/{MAX_STEPS}] | DoRA Cross-Entropy Loss: {loss.item():.6f} | Throughput: {steps_per_sec:.2f} steps/s | VRAM: {vram_used:.2f} GB")
            sys.stdout.flush()
            
        if step_count % 10000 == 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint_step_{step_count}")
            model.save_pretrained(checkpoint_path)
            print(f"\n💾 [CHECKPOINT] Step {step_count} DoRA weights saved successfully.")
            saved_checkpoints.append(checkpoint_path)
            
            if len(saved_checkpoints) > 2:
                oldest_checkpoint = saved_checkpoints.pop(0)
                if os.path.exists(oldest_checkpoint):
                    shutil.rmtree(oldest_checkpoint)
                    print(f"🗑️ [QUOTA CLEANUP] Deleted old checkpoint to save space: {oldest_checkpoint}\n")
            sys.stdout.flush()

final_path = os.path.join(output_dir, "final_dora_weights_100k")
model.save_pretrained(final_path)
print(f"\n🎉 100.000 Steps DoRA Marathon Completed! Weights sealed at: {final_path}")
