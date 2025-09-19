#!/usr/bin/env python3
"""
Effective PPO Training Script for Franka Golf RL
Battle-tested hyperparameters for reliable grasping (Stage-A)
"""

import argparse
import sys
import os
from pathlib import Path
import time
import numpy as np
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from sai_rl import SAIClient
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.torch_layers import MlpExtractor
from environment.effective_wrapper import EffectiveFrankaGolfWrapper

def make_env(rank, seed=0):
    """Create a single environment"""
    def _init():
        sai = SAIClient(comp_id="franka-ml-hiring")
        env = sai.make_env(deterministic_reset=True, hide_overlay=True)
        env = EffectiveFrankaGolfWrapper(env)
        env.reset(seed=seed + rank)
        return env
    return _init

def train_effective_ppo(
    total_timesteps: int = 3000000,  # 3M steps as recommended
    n_envs: int = 8,                 # 8 environments
    n_steps: int = 1024,             # 1024 steps per update
    batch_size: int = 256,           # 256 batch size
    n_epochs: int = 10,              # 10 epochs
    learning_rate: float = 3e-4,     # 3e-4 learning rate
    save_path: str = "experiments/effective_ppo",
    render_interval: int = 10000,
    delay: float = 0.1
):
    """Train effective PPO agent with battle-tested hyperparameters"""
    
    print("🎯 Starting Effective PPO Training (Stage-A: Grasp)")
    print("=" * 70)
    print("📋 Battle-tested settings for reliable grasping")
    print("=" * 70)
    
    # Create vectorized environment
    print("🏌️ Creating vectorized environment...")
    if n_envs == 1:
        vec_env = DummyVecEnv([make_env(0)])
    else:
        vec_env = SubprocVecEnv([make_env(i) for i in range(n_envs)])
    
    # Apply VecNormalize with recommended settings
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.995
    )
    
    print(f"✅ Vectorized environment created: {n_envs} envs")
    print(f"📊 Observation space: {vec_env.observation_space.shape}")
    print(f"🎮 Action space: {vec_env.action_space.shape}")
    
    # Policy architecture (battle-tested)
    policy_kwargs = dict(
        net_arch=[256, 256, 128],
        activation_fn=torch.nn.Tanh,
        log_std_init=-0.2,  # High initial exploration
    )
    
    # Create PPO model with battle-tested hyperparameters
    print("🤖 Creating PPO model with battle-tested hyperparameters...")
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,  # Initial entropy for exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=None,  # Disable tensorboard
    )
    
    print(f"🎯 Starting training for {total_timesteps:,} timesteps...")
    print(f"📊 Rollout size per update: {n_steps * n_envs:,}")
    print(f"⚙️ Learning rate: {learning_rate}")
    print(f"🧠 Network: {policy_kwargs['net_arch']}")
    print("⏸️ Press Ctrl+C to stop training")
    print("=" * 70)
    
    try:
        # Training loop with periodic saving
        save_interval = 100000  # Save every 100k steps
        
        for step in range(0, total_timesteps, save_interval):
            current_steps = min(save_interval, total_timesteps - step)
            
            print(f"🚀 Training for {current_steps:,} steps (total: {step:,}/{total_timesteps:,})")
            
            # Train the model
            model.learn(
                total_timesteps=current_steps,
                reset_num_timesteps=False,
                progress_bar=True
            )
            
            # Save model and normalization stats
            model_path = f"{save_path}_step_{step + current_steps}"
            model.save(model_path)
            vec_env.save(f"{model_path}_vec_normalize.pkl")
            
            print(f"💾 Model saved to {model_path}")
            
            # Entropy annealing (as recommended)
            if step + current_steps >= 1000000 and model.ent_coef > 0.002:
                model.ent_coef = 0.002
                print("🔧 Reduced entropy to 0.002")
            
            if step + current_steps >= 2000000 and model.ent_coef > 0.001:
                model.ent_coef = 0.001
                print("🔧 Reduced entropy to 0.001")
        
        print("✅ Training completed!")
        print(f"💾 Final model saved to {save_path}")
        
        # Save final normalization stats
        vec_env.save(f"{save_path}_vec_normalize.pkl")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        
        # Save current model
        model.save(save_path)
        vec_env.save(f"{save_path}_vec_normalize.pkl")
        print(f"💾 Model saved to {save_path}")
    
    finally:
        # Cleanup
        vec_env.close()
        print("🧹 Cleanup completed")

def test_effective_model(
    model_path: str,
    test_episodes: int = 5,
    render: bool = True
):
    """Test the trained effective PPO model"""
    
    print(f"🧪 Testing Effective PPO Model from {model_path}")
    print("=" * 50)
    
    # Create single environment for testing
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode="human" if render else None, hide_overlay=False)
    env = EffectiveFrankaGolfWrapper(base_env)
    
    # Create vectorized environment for the model
    vec_env = DummyVecEnv([lambda: env])
    
    # Load normalization stats if available
    normalize_path = f"{model_path}_vec_normalize.pkl"
    if os.path.exists(normalize_path):
        vec_env = VecNormalize.load(normalize_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print(f"📊 Loaded normalization stats from {normalize_path}")
    
    # Load model
    model = PPO.load(model_path, env=vec_env)
    
    # Test episodes
    total_rewards = []
    success_count = 0
    grasp_count = 0
    hit_count = 0
    
    for episode in range(test_episodes):
        print(f"\n🎮 Episode {episode + 1}/{test_episodes}")
        
        obs = vec_env.reset()
        episode_reward = 0
        step_count = 0
        
        while True:
            # Get action from trained model
            action, _ = model.predict(obs, deterministic=True)
            
            # Take step
            obs, reward, done, info = vec_env.step(action)
            episode_reward += reward[0]
            step_count += 1
            
            # Check for success
            if info[0].get('success', False):
                success_count += 1
            
            # Check for grasp
            if hasattr(env, 'parser'):
                original_obs = obs[0][:31]  # Take first 31 dimensions
                if env.parser.is_grasped(original_obs):
                    grasp_count += 1
            
            # Episode end
            if done[0]:
                break
        
        total_rewards.append(episode_reward)
        print(f"   Reward: {episode_reward:.2f}, Steps: {step_count}")
        
        # Pause between episodes
        time.sleep(1.0)
    
    # Print test results
    print(f"\n📊 Test Results ({test_episodes} episodes):")
    print(f"   Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"   Success Rate: {success_count / test_episodes:.2%}")
    print(f"   Grasp Rate: {grasp_count / test_episodes:.2%}")
    print(f"   Hit Rate: {hit_count / test_episodes:.2%}")
    print(f"   Best Episode Reward: {np.max(total_rewards):.2f}")
    print(f"   Average Steps: {np.mean([len(total_rewards)]):.1f}")

def main():
    parser = argparse.ArgumentParser(description="Train or test effective PPO agent")
    parser.add_argument("--mode", choices=["train", "test"], default="train",
                       help="Mode: train or test")
    parser.add_argument("--timesteps", type=int, default=3000000,
                       help="Total timesteps for training")
    parser.add_argument("--n_envs", type=int, default=8,
                       help="Number of environments")
    parser.add_argument("--learning_rate", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--n_steps", type=int, default=1024,
                       help="Number of steps per update")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="Batch size")
    parser.add_argument("--n_epochs", type=int, default=10,
                       help="Number of epochs per update")
    parser.add_argument("--save_path", type=str, default="experiments/effective_ppo",
                       help="Path to save/load model")
    parser.add_argument("--test", type=str, default=None,
                       help="Path to model for testing")
    parser.add_argument("--test_episodes", type=int, default=5,
                       help="Number of test episodes")
    parser.add_argument("--no_render", action="store_true",
                       help="Disable rendering during testing")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_effective_ppo(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            save_path=args.save_path
        )
    elif args.mode == "test":
        model_path = args.test or args.save_path
        test_effective_model(
            model_path=model_path,
            test_episodes=args.test_episodes,
            render=not args.no_render
        )

if __name__ == "__main__":
    main()
