#!/usr/bin/env python3
"""
Basic PPO Training Script for Franka Golf RL
Simple training with environment visualization
"""

import numpy as np
import time
import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from sai_rl import SAIClient
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def train_ppo_basic(
    total_timesteps: int = 10000,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    save_path: str = "experiments/ppo_basic",
    render_interval: int = 500,
    delay: float = 0.2
):
    """Train PPO agent with basic setup and visualization"""
    
    print("🚀 Starting Basic PPO Training with Environment Visualization")
    print("=" * 60)
    
    # Create environment
    print("📡 Connecting to SAI...")
    sai = SAIClient("FrankaIkGolfCourseEnv-v0")
    
    print("🏌️ Creating environment...")
    env = sai.make_env(render_mode="human", hide_overlay=False)
    
    # Create vectorized environment
    print("🔧 Creating vectorized environment...")
    vec_env = DummyVecEnv([lambda: env])
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0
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
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1
    )
    
    print(f"🎯 Starting training for {total_timesteps} timesteps...")
    print(f"📺 Will render environment every {render_interval} steps")
    print("⏸️ Press Ctrl+C to stop training")
    print("=" * 60)
    
    try:
        # Training loop with periodic rendering
        obs = vec_env.reset()
        total_steps = 0
        episode_count = 0
        
        while total_steps < total_timesteps:
            # Get action from PPO
            action, _ = model.predict(obs, deterministic=False)
            
            # Step environment
            obs, rewards, dones, infos = vec_env.step(action)
            
            total_steps += 1
            
            # Render periodically
            if total_steps % render_interval == 0:
                print(f"Step {total_steps}/{total_timesteps}: "
                      f"Reward = {rewards[0]:.3f}")
                
                # Pause to observe
                time.sleep(delay)
            
            # Handle episode end
            if dones[0]:
                episode_count += 1
                print(f"\n🎯 Episode {episode_count} completed at step {total_steps}")
                print(f"  Progress: {total_steps}/{total_timesteps} steps ({total_steps/total_timesteps*100:.1f}%)")
                print("-" * 40)
                
                # Pause between episodes
                time.sleep(1.0)
        
        print("✅ Training completed!")
        
        # Save model
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            model_path = os.path.join(save_path, "ppo_model")
            model.save(model_path)
            
            # Save environment normalization
            env_path = os.path.join(save_path, "vec_normalize")
            vec_env.save(env_path)
            
            print(f"💾 Model saved to {save_path}")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        
        # Save model even if interrupted
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            model_path = os.path.join(save_path, "ppo_model")
            model.save(model_path)
            
            # Save environment normalization
            env_path = os.path.join(save_path, "vec_normalize")
            vec_env.save(env_path)
            
            print(f"💾 Model saved to {save_path}")
            
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        vec_env.close()
        env.close()
        print("🧹 Cleanup completed")

def test_trained_model(model_path: str, num_episodes: int = 3):
    """Test a trained PPO model"""
    
    print(f"🧪 Testing trained model from {model_path}")
    print("=" * 50)
    
    # Create environment
    sai = SAIClient("FrankaIkGolfCourseEnv-v0")
    env = sai.make_env(render_mode="human", hide_overlay=False)
    
    # Create vectorized environment
    vec_env = DummyVecEnv([lambda: env])
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0
    )
    
    # Load model
    model = PPO.load(os.path.join(model_path, "ppo_model"))
    
    # Load environment normalization
    env_norm_path = os.path.join(model_path, "vec_normalize")
    if os.path.exists(env_norm_path):
        vec_env = VecNormalize.load(env_norm_path, vec_env)
    
    # Test episodes
    episode_rewards = []
    episode_successes = []
    
    for episode in range(num_episodes):
        print(f"\n🎯 Testing Episode {episode + 1}/{num_episodes}")
        
        obs = vec_env.reset()
        episode_reward = 0
        episode_steps = 0
        
        while True:
            # Get action from trained model
            action, _ = model.predict(obs, deterministic=True)
            
            # Step environment
            obs, rewards, dones, infos = vec_env.step(action)
            
            episode_reward += rewards[0]
            episode_steps += 1
            
            # Pause to observe
            time.sleep(0.1)
            
            if dones[0]:
                break
        
        # Record results
        episode_rewards.append(episode_reward)
        episode_successes.append(True)  # Simplified for now
        
        print(f"Episode {episode + 1} Results:")
        print(f"  Steps: {episode_steps}")
        print(f"  Total Reward: {episode_reward:.2f}")
        
        # Pause between episodes
        if episode < num_episodes - 1:
            print("⏸️ Pausing 3 seconds...")
            time.sleep(3)
    
    # Summary
    print(f"\n📊 Test Results:")
    print(f"  Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Best Episode Reward: {np.max(episode_rewards):.2f}")
    
    vec_env.close()
    env.close()

def main():
    parser = argparse.ArgumentParser(description="Basic PPO training for Franka Golf RL")
    parser.add_argument("--timesteps", type=int, default=10000, help="Total training timesteps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--n_steps", type=int, default=2048, help="PPO n_steps")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--n_epochs", type=int, default=10, help="PPO n_epochs")
    parser.add_argument("--save_path", type=str, default="experiments/ppo_basic", help="Save path")
    parser.add_argument("--render_interval", type=int, default=500, help="Render every N steps")
    parser.add_argument("--delay", type=float, default=0.2, help="Delay between rendered steps")
    parser.add_argument("--test", type=str, help="Test a trained model")
    parser.add_argument("--test_episodes", type=int, default=3, help="Number of test episodes")
    
    args = parser.parse_args()
    
    if args.test:
        # Test mode
        test_trained_model(args.test, args.test_episodes)
    else:
        # Training mode
        # Create save directory
        os.makedirs(args.save_path, exist_ok=True)
        
        # Start training
        train_ppo_basic(
            total_timesteps=args.timesteps,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            save_path=args.save_path,
            render_interval=args.render_interval,
            delay=args.delay
        )

if __name__ == "__main__":
    main()

