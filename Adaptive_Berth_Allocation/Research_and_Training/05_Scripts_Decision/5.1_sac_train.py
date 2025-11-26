import os
import sys
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback

# Add root directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(root_dir)

# Import Environment
import importlib.util
spec_env = importlib.util.spec_from_file_location("rl_environment", os.path.join(current_dir, "5.2_rl_environment.py"))
rl_environment = importlib.util.module_from_spec(spec_env)
spec_env.loader.exec_module(rl_environment)
BerthAllocationEnv = rl_environment.BerthAllocationEnv

def train_sac_agent():
    print("Initializing Environment...")
    env = BerthAllocationEnv()
    
    print("Initializing SAC Agent...")
    model = SAC(
        "MlpPolicy", 
        env, 
        verbose=1,
        learning_rate=3e-4,
        buffer_size=10000,
        batch_size=64,
        ent_coef='auto',
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=1,
        tensorboard_log=os.path.join(root_dir, "Research_and_Training", "logs", "sac_tensorboard")
    )
    
    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=1000,
        save_path=os.path.join(root_dir, "Research_and_Training", "03_Models", "checkpoints"),
        name_prefix="sac_model"
    )
    
    print("Starting Training...")
    total_timesteps = 10000 # Adjust as needed
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback, log_interval=10)
    
    print("Training Finished.")
    
    # Save Final Model
    save_path = os.path.join(root_dir, "Research_and_Training", "03_Models", "sac_agent_final")
    model.save(save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train_sac_agent()
