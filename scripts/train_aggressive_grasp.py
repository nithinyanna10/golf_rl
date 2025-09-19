#!/usr/bin/env python3
"""
Aggressive Grasp PPO Training Script
Trains with very strong grasping incentives and penalties
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
import torch
import numpy as np

from environment.aggressive_grasp_wrapper import AggressiveGraspWrapper
from sai_rl import SAIClient

def make_env():
    """Create a single environment"""
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode=None, hide_overlay=True)
    return AggressiveGraspWrapper(base_env)

def train_aggressive_grasp_ppo(
    total_timesteps: int = 500000,
    n_envs: int = 4,
    n_steps: int = 1024,
    batch_size: int = 256,
    n_epochs: int = 10,
    learning_rate: float = 3e-4,
    save_path: str = "experiments/aggressive_grasp_ppo"
):
    """Train PPO with aggressive grasp wrapper"""
    
    print("🔥 Starting Aggressive Grasp PPO Training")
    print("=" * 50)
    print(f"📊 Total timesteps: {total_timesteps:,}")
    print(f"🌍 Number of environments: {n_envs}")
    print(f"📈 Steps per update: {n_steps}")
    print(f"📦 Batch size: {batch_size}")
    print(f"🔄 Epochs per update: {n_epochs}")
    print(f"📚 Learning rate: {learning_rate}")
    print(f"💾 Save path: {save_path}")
    print("🔥 Very strong grasping incentives + penalties enabled")
    print("=" * 50)
    
    # Create save directory
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Create vectorized environment
    print("🏗️ Creating environments...")
    vec_env = SubprocVecEnv([make_env for _ in range(n_envs)])
    
    # Add normalization
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=False,  # Don't normalize rewards to see real values
        clip_obs=10.0,
        clip_reward=None    # No reward clipping to see real rewards
    )
    
    # Policy network architecture
    policy_kwargs = dict(
        net_arch=[256, 256, 128],
        activation_fn=torch.nn.Tanh,
        log_std_init=-0.5,
    )
    
    # Create PPO model
    print("🤖 Creating PPO model...")
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.3,
        ent_coef=0.008,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=None,
    )
    
    print("🚀 Starting training...")
    print(f"🎯 Training for {total_timesteps:,} timesteps...")
    print("⏸️ Press Ctrl+C to stop training")
    print("=" * 70)
    
    try:
        # Train the model for the full duration
        model.learn(
            total_timesteps=total_timesteps,
            progress_bar=True
        )
        
        print("✅ Training completed!")
        print(f"💾 Final model saved to {save_path}")
        
        # Save final model and normalization stats
        model.save(save_path)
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

def test_aggressive_grasp_model(
    model_path: str,
    test_episodes: int = 5,
    render: bool = True
):
    """Test the trained aggressive grasp model"""
    
    print(f"🧪 Testing Aggressive Grasp Model from {model_path}")
    print("=" * 50)
    
    # Create single environment for testing
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode="human" if render else None, hide_overlay=False)
    env = AggressiveGraspWrapper(base_env)
    
    # Create simple vectorized environment
    vec_env = SubprocVecEnv([lambda: env])
    
    # Load normalization stats if available
    normalize_path = f"{model_path}_vec_normalize.pkl"
    if os.path.exists(normalize_path):
        vec_env = VecNormalize.load(normalize_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print(f"📊 Loaded normalization stats from {normalize_path}")
    
    # Load model
    model = PPO.load(model_path, env=vec_env)
    print(f"🤖 Loaded model with {model.num_timesteps:,} timesteps")
    
    # Test episodes
    total_rewards = []
    success_count = 0
    grasp_count = 0
    hit_count = 0
    grasp_attempts_total = 0
    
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
            
            # Check if episode is done
            if done[0]:
                break
        
        total_rewards.append(episode_reward)
        
        # Check success metrics
        if hasattr(env, 'episode_success') and env.episode_success:
            success_count += 1
        if hasattr(env, 'grasp_attempted') and env.grasp_attempted:
            grasp_count += 1
        if hasattr(env, 'ball_hit') and env.ball_hit:
            hit_count += 1
        
        # Get grasp attempts from wrapper
        if hasattr(env, 'grasp_attempts'):
            grasp_attempts_total += env.grasp_attempts
        
        print(f"📊 Episode {episode + 1}: Reward={episode_reward:.2f}, Steps={step_count}")
        if hasattr(env, 'grasp_attempts'):
            print(f"🤏 Grasp attempts: {env.grasp_attempts}")
        if hasattr(env, 'close_to_club'):
            print(f"🎯 Close to club: {env.close_to_club}")
        if hasattr(env, 'steps_close_without_grasp'):
            print(f"⏰ Steps close without grasp: {env.steps_close_without_grasp}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("📈 TEST RESULTS SUMMARY")
    print("=" * 50)
    print(f"🎯 Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"✅ Success Rate: {success_count}/{test_episodes} ({success_count/test_episodes:.1%})")
    print(f"🤏 Grasp Rate: {grasp_count}/{test_episodes} ({grasp_count/test_episodes:.1%})")
    print(f"🏌️ Hit Rate: {hit_count}/{test_episodes} ({hit_count/test_episodes:.1%})")
    print(f"🎯 Total Grasp Attempts: {grasp_attempts_total}")
    print(f"🎯 Avg Grasp Attempts per Episode: {grasp_attempts_total/test_episodes:.1f}")
    
    vec_env.close()

def main():
    parser = argparse.ArgumentParser(description="Train Aggressive Grasp PPO Agent")
    parser.add_argument("--mode", choices=["train", "test"], default="train", 
                       help="Mode: train or test")
    parser.add_argument("--timesteps", type=int, default=500000,
                       help="Total timesteps for training")
    parser.add_argument("--n_envs", type=int, default=4,
                       help="Number of parallel environments")
    parser.add_argument("--n_steps", type=int, default=1024,
                       help="Steps per update")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="Batch size")
    parser.add_argument("--save_path", type=str, default="experiments/aggressive_grasp_ppo",
                       help="Path to save/load model")
    parser.add_argument("--test_episodes", type=int, default=5,
                       help="Number of test episodes")
    parser.add_argument("--render", action="store_true",
                       help="Render during testing")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_aggressive_grasp_ppo(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            save_path=args.save_path
        )
    elif args.mode == "test":
        test_aggressive_grasp_model(
            model_path=args.save_path,
            test_episodes=args.test_episodes,
            render=args.render
        )

if __name__ == "__main__":
    main()
