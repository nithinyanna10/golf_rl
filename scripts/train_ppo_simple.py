#!/usr/bin/env python3
"""
Simple PPO Training Script for Franka Golf RL
Shows environment visualization during training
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
from agents.ppo_agent import PPOAgent
from environment.env_wrapper import FrankaGolfWrapper

def train_ppo_simple(
    total_timesteps: int = 50000,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    save_path: str = "experiments/ppo_model",
    render_interval: int = 1000,  # Render every N steps
    delay: float = 0.1
):
    """Train PPO agent with simple visualization"""
    
    print("🚀 Starting Simple PPO Training with Environment Visualization")
    print("=" * 60)
    
    # Create environment
    print("📡 Connecting to SAI...")
    sai = SAIClient("FrankaIkGolfCourseEnv-v0")
    
    print("🏌️ Creating environment...")
    env = sai.make_env(render_mode="human", hide_overlay=False)
    
    # Wrap environment
    print("🔧 Wrapping environment...")
    wrapped_env = FrankaGolfWrapper(env, reward_shaping=True, normalize_obs=True)
    
    # Create PPO agent
    print("🤖 Creating PPO agent...")
    ppo_agent = PPOAgent(
        wrapped_env.action_space, 
        wrapped_env.observation_space,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs
    )
    
    # Create model
    ppo_agent.create_model(wrapped_env)
    
    print(f"🎯 Starting training for {total_timesteps} timesteps...")
    print(f"📺 Will render environment every {render_interval} steps")
    print("⏸️ Press Ctrl+C to stop training")
    print("=" * 60)
    
    try:
        # Training loop
        obs, info = wrapped_env.reset()
        total_steps = 0
        episode_count = 0
        
        while total_steps < total_timesteps:
            # Get action from PPO
            action = ppo_agent.act(obs, deterministic=False)
            
            # Step environment
            obs, reward, terminated, truncated, info = wrapped_env.step(action)
            
            total_steps += 1
            
            # Render periodically
            if total_steps % render_interval == 0:
                print(f"Step {total_steps}/{total_timesteps}: "
                      f"Reward = {reward:.3f}, "
                      f"Episode Reward = {info.get('episode_reward', 0):.2f}, "
                      f"Success = {info.get('success', False)}")
                
                # Pause to observe
                time.sleep(delay)
            
            # Handle episode end
            if terminated or truncated:
                episode_count += 1
                episode_reward = info.get('episode_reward', 0)
                episode_steps = info.get('episode_steps', 0)
                success = info.get('success', False)
                
                print(f"\n🎯 Episode {episode_count} completed:")
                print(f"  Steps: {episode_steps}")
                print(f"  Total Reward: {episode_reward:.2f}")
                print(f"  Success: {success}")
                print(f"  Progress: {total_steps}/{total_timesteps} steps ({total_steps/total_timesteps*100:.1f}%)")
                print("-" * 40)
                
                # Reset for next episode
                obs, info = wrapped_env.reset()
                
                # Pause between episodes
                time.sleep(1.0)
        
        print("✅ Training completed!")
        
        # Final statistics
        stats = wrapped_env.get_episode_stats()
        if stats:
            print("\n📊 Final Training Statistics:")
            print(f"  Total Episodes: {stats['total_episodes']}")
            print(f"  Average Reward: {stats['avg_reward']:.2f}")
            print(f"  Best Reward: {stats['best_reward']:.2f}")
            print(f"  Average Length: {stats['avg_length']:.1f}")
            print(f"  Success Rate: {stats['success_rate']:.1%}")
        
        # Save model
        if save_path:
            ppo_agent.save(save_path)
            print(f"💾 Model saved to {save_path}")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        
        # Save model even if interrupted
        if save_path:
            ppo_agent.save(save_path)
            print(f"💾 Model saved to {save_path}")
            
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        wrapped_env.close()
        env.close()
        print("🧹 Cleanup completed")

def test_trained_model(model_path: str, num_episodes: int = 3):
    """Test a trained PPO model"""
    
    print(f"🧪 Testing trained model from {model_path}")
    print("=" * 50)
    
    # Create environment
    sai = SAIClient("FrankaIkGolfCourseEnv-v0")
    env = sai.make_env(render_mode="human", hide_overlay=False)
    wrapped_env = FrankaGolfWrapper(env, reward_shaping=True, normalize_obs=True)
    
    # Create and load PPO agent
    ppo_agent = PPOAgent(wrapped_env.action_space, wrapped_env.observation_space)
    ppo_agent.load(model_path)
    
    # Test episodes
    episode_rewards = []
    episode_successes = []
    
    for episode in range(num_episodes):
        print(f"\n🎯 Testing Episode {episode + 1}/{num_episodes}")
        
        obs, info = wrapped_env.reset()
        episode_reward = 0
        episode_steps = 0
        
        while True:
            # Get action from trained model
            action = ppo_agent.act(obs, deterministic=True)
            
            # Step environment
            obs, reward, terminated, truncated, info = wrapped_env.step(action)
            
            episode_reward += reward
            episode_steps += 1
            
            # Pause to observe
            time.sleep(0.1)
            
            if terminated or truncated:
                break
        
        # Record results
        episode_rewards.append(episode_reward)
        episode_successes.append(info.get('success', False))
        
        print(f"Episode {episode + 1} Results:")
        print(f"  Steps: {episode_steps}")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Success: {info.get('success', False)}")
        
        # Pause between episodes
        if episode < num_episodes - 1:
            print("⏸️ Pausing 3 seconds...")
            time.sleep(3)
    
    # Summary
    print(f"\n📊 Test Results:")
    print(f"  Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Success Rate: {np.mean(episode_successes):.1%}")
    print(f"  Best Episode Reward: {np.max(episode_rewards):.2f}")
    
    wrapped_env.close()
    env.close()

def main():
    parser = argparse.ArgumentParser(description="Simple PPO training for Franka Golf RL")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--n_steps", type=int, default=2048, help="PPO n_steps")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--n_epochs", type=int, default=10, help="PPO n_epochs")
    parser.add_argument("--save_path", type=str, default="experiments/ppo_model", help="Save path")
    parser.add_argument("--render_interval", type=int, default=1000, help="Render every N steps")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay between rendered steps")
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
        train_ppo_simple(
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
