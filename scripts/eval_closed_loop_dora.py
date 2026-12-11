import os
import sys
import time
import numpy as np
from PIL import Image

# Grafik motoru kilitlerini cluster modunda esnet
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["MUJOCO_GL"] = "egl"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- FIXED PYTHON PATH FOR PRISMATIC ENVIRONMENT ---
project_root = "/ari/users/eodubek/VLA_Project"
prismatic_parent = os.path.join(project_root, "code") 
libero_parent = os.path.join(project_root, "LIBERO")

sys.path.insert(0, prismatic_parent)                          
sys.path.insert(0, libero_parent)                             
sys.path.insert(0, os.path.join(libero_parent, "libero"))     

import torch
from transformers import AutoProcessor
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from peft import PeftModel
from libero.libero.envs.env_wrapper import ControlEnv

def run_vla_dora_eval():
    output_dir = "/ari/users/eodubek/VLA_Project/outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    base_model_id = "openvla/openvla-7b"
    # 🎯 DoRA 100K TAZE CHECKPOINT YOLUNU BAĞLIYORUZ
    dora_weights_path = "/ari/users/eodubek/VLA_Project/checkpoints/openvla_dora_100ksteps/checkpoint_step_100000"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("\n" + "="*85)
    print("🎓 ITU DEEP LEARNING PEFT PERFORMANCE - 100K DoRA CLOSED-LOOP EVALUATION 🎓")
    print("="*85)
    print(f"📋 Target Model        : {base_model_id}")
    print(f"🔒 DoRA Adapter Path   : {dora_weights_path}")
    print(f"🧮 Hardware Device     : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("="*85 + "\n")
    sys.stdout.flush()
    
    # Model ve işlemci yüklemesi
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    base_model = OpenVLAForActionPrediction.from_pretrained(
        base_model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
    ).to(device)
    
    # 🎯 PeftModel ağırlıkları yüklerken DoRA mimarisini (use_dora=True) checkpoint içerisinden otomatik tanır
    vla = PeftModel.from_pretrained(base_model, dora_weights_path).to(device)
    vla.eval()

    unnorm_key = "fractal20220817_data"

    # 🎯 SADECE ODAKLANDIĞIMIZ 2 ANA GÖREV AKTİF
    tasks = [
        {
            "name": "turn_on_stove", 
            "bddl": "/ari/users/eodubek/VLA_Project/LIBERO/libero/libero/bddl_files/custom_libero_10/KITCHEN_SCENE3_turn_on_the_stove.bddl", 
            "prompt": "turn on the stove"
        },
        {
            "name": "put_bowl_on_stove", 
            "bddl": "/ari/users/eodubek/VLA_Project/LIBERO/libero/libero/bddl_files/custom_libero_10/KITCHEN_SCENE8_put_bowl_on_stove.bddl", 
            "prompt": "put the bowl on the stove"
        }
    ]

    NUM_TRIALS = 10  
    MAX_STEPS = 2000  # En kararlı altın oran adımı sınırımız
    task_reports = {}

    for task in tasks:
        print("\n" + "-"*85)
        print(f"🎬 CLOSED-LOOP DORA EVALUATING TASK: {task['name'].upper()}")
        print(f"📝 Prompt Instruction: '{task['prompt']}'")
        print("-"*85)
        sys.stdout.flush()
        
        task_success_count = 0
        successful_steps = []
        inference_times = []
        all_actions = []
        
        for trial in range(NUM_TRIALS):
            try:
                env = ControlEnv(
                    bddl_file_name=task["bddl"], robots=["Panda"], 
                    camera_widths=256, camera_heights=256, camera_names=["frontview"] 
                )
                obs = env.reset()
                trial_success = False
                
                for step in range(MAX_STEPS):
                    raw_img = obs.get("frontview_image")
                    frame = (raw_img * 255).astype(np.uint8)
                    frame = np.flipud(frame)
                    input_img = Image.fromarray(frame).convert("RGB")
                    
                    t_start = time.time()
                    
                    inputs = processor(text=task["prompt"], images=input_img, return_tensors="pt").to(device)
                    
                    if "pixel_values" in inputs:
                        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                    
                    with torch.no_grad():
                        action = vla.predict_action(
                            input_ids=inputs["input_ids"], 
                            pixel_values=inputs["pixel_values"], 
                            unnorm_key=unnorm_key
                        )

                    if isinstance(action, torch.Tensor):
                        action = action.detach().cpu().numpy()
                    action = np.array(action, dtype=np.float64).flatten()
                    
                    action = np.clip(action, -1.0, 1.0)
                    
                    if action.shape[0] < 7:
                        padded_action = np.zeros(7, dtype=np.float64)
                        padded_action[:action.shape[0]] = action
                        action = padded_action
                    else:
                        action = action[:7]

                    t_end = time.time()
                    inference_times.append((t_end - t_start) * 1000) 
                    all_actions.append(action)

                    obs, reward, done, info = env.step(action)
                    
                    is_success = False
                    if done or (reward and reward > 0.0):
                        is_success = True
                    elif isinstance(info, dict) and info.get("success", False):
                        is_success = True
                        
                    if is_success:
                        trial_success = True
                        successful_steps.append(step + 1)
                        img_path = os.path.join(output_dir, f"DORA_SUCCESS_100K_{task['name'].upper()}_trial_{trial+1}.png")
                        input_img.save(img_path)
                        break
                        
                    # 🎯 KORUYUCU KİLİT: Simülasyon sonlandıysa çökme fırlatmadan güvenle kır
                    if done:
                        break
                
                if trial_success:
                    task_success_count += 1
                    print(f"  ├─ Trial {trial+1:02d}/{NUM_TRIALS}: SUCCESS ✅ | Completed in {step+1} steps.")
                else:
                    print(f"  ├─ Trial {trial+1:02d}/{NUM_TRIALS}: FAILED  ❌ | Reached limit or env terminated at {step+1} steps.")
                sys.stdout.flush()

            except Exception as e:
                print(f"  ├─ Trial {trial+1:02d}/{NUM_TRIALS}: EXCEPTION ERROR 💥 | {e}")
                sys.stdout.flush()
            finally:
                if 'env' in locals(): env.close()

        s_rate = (task_success_count / NUM_TRIALS) * 100
        avg_steps = np.mean(successful_steps) if len(successful_steps) > 0 else 0.0
        avg_latency = np.mean(inference_times) if len(inference_times) > 0 else 0.0
        
        if len(all_actions) > 0:
            action_mat = np.array(all_actions)
            act_min = np.min(action_mat)
            act_max = np.max(action_mat)
        else:
            act_min, act_max = 0.0, 0.0
        
        task_reports[task["name"]] = {
            "success_rate": s_rate,
            "avg_steps": avg_steps,
            "avg_latency_ms": avg_latency,
            "act_min": act_min,
            "act_max": act_max
        }

    print("\n" + "="*95)
    print("🏆 FINAL 100K OPENVLA DoRA CLOSED-LOOP PERFORMANCE MATRIX (ITU LAB) 🏆")
    print("="*95)
    print(f"{'Task Name':<25} | {'Success Rate':<12} | {'Avg Steps':<10} | {'Latency (ms)':<13} | {'Action Range (Min/Max)':<22}")
    print("-"*95)
    for name, stats in task_reports.items():
        range_str = f"[{stats['act_min']:.2f}, {stats['act_max']:.2f}]"
        print(f"{name:<25} | {stats['success_rate']:>10.1f}% | {stats['avg_steps']:>10.1f} | {stats['avg_latency_ms']:>12.2f} | {range_str:<22}")
    print("="*95)
    sys.stdout.flush()

if __name__ == "__main__":
    run_vla_dora_eval()
