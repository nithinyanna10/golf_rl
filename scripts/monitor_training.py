#!/usr/bin/env python3
"""
Training Monitor for Franka Golf RL
Allows visual monitoring of training progress with real-time episode viewing
"""

import argparse
import sys
import os
import time
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from sai_rl import SAIClient
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from environment.balanced_smooth_wrapper import BalancedSmoothFrankaGolfWrapper

def monitor_training_progress(
    model_path: str,
    check_interval: int = 10000,  # Check every 10k steps
    render_episodes: int = 3,     # Number of episodes to render
    save_path: str = "experiments/balanced_ppo_long"
):
    """Monitor training progress with visual episodes"""
    
    print("👁️ Training Monitor Started")
    print("=" * 50)
    print(f"📁 Monitoring: {model_path}")
    print(f"⏱️ Check interval: {check_interval:,} steps")
    print(f"🎬 Render episodes: {render_episodes}")
    print("=" * 50)
    
    last_check = 0
    
    while True:
        try:
            # Check if model exists
            if not os.path.exists(model_path):
                print(f"⏳ Waiting for model at {model_path}...")
                time.sleep(30)
                continue
            
            # Get model file size to check if it's being updated
            model_size = os.path.getsize(model_path)
            
            # Check if model has been updated
            if model_size > last_check:
                print(f"\n🔄 Model updated! Size: {model_size:,} bytes")
                last_check = model_size
                
                # Test the current model
                test_current_model(model_path, render_episodes)
                
                # Wait before next check
                print(f"⏳ Waiting {check_interval:,} steps before next check...")
                time.sleep(check_interval / 1000)  # Approximate wait time
            else:
                print(".", end="", flush=True)
                time.sleep(10)
                
        except KeyboardInterrupt:
            print("\n⏹️ Monitoring stopped by user")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            time.sleep(30)

def test_current_model(model_path: str, num_episodes: int = 3):
    """Test the current model with visual episodes"""
    
    print(f"\n🧪 Testing Current Model: {model_path}")
    print("=" * 40)
    
    try:
        # Create environment for testing
        sai = SAIClient(comp_id="franka-ml-hiring")
        base_env = sai.make_env(render_mode="human", hide_overlay=False)
        env = BalancedSmoothFrankaGolfWrapper(base_env)
        
        # Create vectorized environment for the model
        vec_env = DummyVecEnv([lambda: env])
        
        # Load normalization stats if available
        normalize_path = f"{model_path}_vec_normalize.pkl"
        if os.path.exists(normalize_path):
            vec_env = VecNormalize.load(normalize_path, vec_env)
            vec_env.training = False
            vec_env.norm_reward = False
            print(f"📊 Loaded normalization stats")
        
        # Load model
        model = PPO.load(model_path, env=vec_env)
        
        # Test episodes
        total_rewards = []
        success_count = 0
        grasp_count = 0
        hit_count = 0
        episode_lengths = []
        
        for episode in range(num_episodes):
            print(f"\n🎮 Episode {episode + 1}/{num_episodes}")
            print("🎬 Rendering episode... (watch the visualization)")
            
            obs = vec_env.reset()
            episode_reward = 0
            step_count = 0
            grasped_this_episode = False
            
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
                    if env.parser.is_grasped(original_obs) and not grasped_this_episode:
                        grasp_count += 1
                        grasped_this_episode = True
                        print(f"   🎯 GRASPED at step {step_count}!")
                
                # Check for hit
                if info[0].get('ball_hit', False):
                    hit_count += 1
                    print(f"   ⚡ BALL HIT at step {step_count}!")
                
                # Episode end
                if done[0]:
                    break
                
                # Add small delay for visualization
                time.sleep(0.01)
            
            total_rewards.append(episode_reward)
            episode_lengths.append(step_count)
            print(f"   ✅ Episode completed: Reward={episode_reward:.2f}, Steps={step_count}")
            
            # Pause between episodes
            if episode < num_episodes - 1:
                print("⏸️ Pausing 3 seconds before next episode...")
                time.sleep(3)
        
        # Print test results
        print(f"\n📊 Test Results ({num_episodes} episodes):")
        print(f"   Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
        print(f"   Average Steps: {np.mean(episode_lengths):.1f}")
        print(f"   Success Rate: {success_count / num_episodes:.2%}")
        print(f"   Grasp Rate: {grasp_count / num_episodes:.2%}")
        print(f"   Hit Rate: {hit_count / num_episodes:.2%}")
        print(f"   Best Episode Reward: {np.max(total_rewards):.2f}")
        
        # Progress assessment
        if grasp_count > 0:
            print(f"🎉 PROGRESS: Agent is grasping! ({grasp_count}/{num_episodes} episodes)")
        else:
            print("📈 Agent is still learning to grasp...")
        
        if success_count > 0:
            print(f"🏆 EXCELLENT: Agent completed the task! ({success_count}/{num_episodes} episodes)")
        
        # Cleanup
        vec_env.close()
        
    except Exception as e:
        print(f"❌ Error testing model: {e}")

def quick_test_latest_model(save_path: str = "experiments/balanced_ppo_long"):
    """Quick test of the latest saved model"""
    
    # Find the latest model
    model_files = []
    for file in os.listdir(save_path):
        if file.startswith("balanced_ppo_long_step_") and file.endswith(".zip"):
            model_files.append(file)
    
    if not model_files:
        print(f"❌ No models found in {save_path}")
        return
    
    # Get the latest model (highest step number)
    latest_model = sorted(model_files, key=lambda x: int(x.split("_step_")[1].split(".")[0]))[-1]
    latest_model_path = os.path.join(save_path, latest_model)
    
    print(f"🔍 Testing latest model: {latest_model}")
    test_current_model(latest_model_path, num_episodes=2)

def main():
    parser = argparse.ArgumentParser(description="Monitor training progress with visual episodes")
    parser.add_argument("--mode", choices=["monitor", "test"], default="monitor",
                       help="Mode: monitor training or test specific model")
    parser.add_argument("--model_path", type=str, default="experiments/balanced_ppo_long",
                       help="Path to model for monitoring/testing")
    parser.add_argument("--check_interval", type=int, default=10000,
                       help="Check interval in steps")
    parser.add_argument("--render_episodes", type=int, default=3,
                       help="Number of episodes to render")
    parser.add_argument("--quick_test", action="store_true",
                       help="Quick test of latest model")
    
    args = parser.parse_args()
    
    if args.quick_test:
        quick_test_latest_model(args.model_path)
    elif args.mode == "monitor":
        monitor_training_progress(
            model_path=args.model_path,
            check_interval=args.check_interval,
            render_episodes=args.render_episodes
        )
    elif args.mode == "test":
        test_current_model(args.model_path, args.render_episodes)

if __name__ == "__main__":
    main()
