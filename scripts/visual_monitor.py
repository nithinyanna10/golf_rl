#!/usr/bin/env python3
"""
Visual Training Monitor for Franka Golf RL
Shows training progress and allows watching episodes with rendering
"""

import argparse
import sys
import os
import time
import numpy as np
from pathlib import Path
import json

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from sai_rl import SAIClient
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from environment.balanced_smooth_wrapper import BalancedSmoothFrankaGolfWrapper

def check_training_progress(save_path: str):
    """Check current training progress"""
    model_path = f"{save_path}.zip"
    normalize_path = f"{save_path}_vec_normalize.pkl"
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return None
    
    try:
        # Load model to get training info
        model = PPO.load(model_path)
        print(f"✅ Model found at {model_path}")
        print(f"   Total timesteps: {model.num_timesteps:,}")
        print(f"   Learning rate: {model.learning_rate}")
        
        # Check if normalization stats exist
        if os.path.exists(normalize_path):
            print(f"✅ Normalization stats found at {normalize_path}")
        else:
            print(f"⚠️  Normalization stats not found")
        
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def watch_episode(model_path: str, episode_num: int = 1, render: bool = True):
    """Watch a single episode with the trained model"""
    print(f"\n🎮 Watching Episode {episode_num}")
    print("=" * 50)
    
    # Create environment with rendering
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode="human" if render else None, hide_overlay=False)
    env = BalancedSmoothFrankaGolfWrapper(base_env)
    
    # Create vectorized environment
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
    
    # Run episode
    obs = vec_env.reset()
    episode_reward = 0
    step_count = 0
    grasp_attempts = 0
    success = False
    
    print(f"🚀 Starting episode...")
    
    while True:
        # Get action from model
        action, _ = model.predict(obs, deterministic=True)
        
        # Take step
        obs, reward, done, info = vec_env.step(action)
        episode_reward += reward[0]
        step_count += 1
        
        # Check for grasp attempts
        if hasattr(env, 'parser'):
            original_obs = obs[0][:31]
            if env.parser.is_grasped(original_obs):
                grasp_attempts += 1
        
        # Check for success
        if info[0].get('success', False):
            success = True
        
        # Print progress every 50 steps
        if step_count % 50 == 0:
            print(f"   Step {step_count}: Reward={episode_reward:.2f}, Grasp attempts={grasp_attempts}")
        
        # Episode end
        if done[0]:
            break
    
    print(f"\n📊 Episode Results:")
    print(f"   Total Steps: {step_count}")
    print(f"   Total Reward: {episode_reward:.2f}")
    print(f"   Grasp Attempts: {grasp_attempts}")
    print(f"   Success: {success}")
    print(f"   Termination: {info[0].get('termination_reason', 'unknown')}")
    
    return {
        'steps': step_count,
        'reward': episode_reward,
        'grasp_attempts': grasp_attempts,
        'success': success
    }

def monitor_training(save_path: str, check_interval: int = 50000, watch_episodes: int = 2):
    """Monitor training progress and watch episodes"""
    print(f"🔍 Monitoring training at {save_path}")
    print(f"📊 Checking progress every {check_interval:,} steps")
    print(f"🎮 Watching {watch_episodes} episodes per check")
    print("=" * 60)
    
    last_timesteps = 0
    
    while True:
        try:
            # Check current progress
            model = check_training_progress(save_path)
            
            if model is not None:
                current_timesteps = model.num_timesteps
                progress = current_timesteps - last_timesteps
                
                if progress > 0:
                    print(f"\n📈 Progress: +{progress:,} steps (Total: {current_timesteps:,})")
                    
                    # Watch episodes if enough progress
                    if progress >= check_interval:
                        print(f"\n🎬 Watching {watch_episodes} episodes...")
                        episode_results = []
                        
                        for i in range(watch_episodes):
                            result = watch_episode(save_path, episode_num=i+1, render=True)
                            episode_results.append(result)
                            
                            # Pause between episodes
                            if i < watch_episodes - 1:
                                print("\n⏸️  Pausing 3 seconds before next episode...")
                                time.sleep(3)
                        
                        # Summary
                        avg_reward = np.mean([r['reward'] for r in episode_results])
                        avg_steps = np.mean([r['steps'] for r in episode_results])
                        success_rate = np.mean([r['success'] for r in episode_results])
                        grasp_rate = np.mean([r['grasp_attempts'] for r in episode_results])
                        
                        print(f"\n📊 Episode Summary:")
                        print(f"   Average Reward: {avg_reward:.2f}")
                        print(f"   Average Steps: {avg_steps:.1f}")
                        print(f"   Success Rate: {success_rate:.1%}")
                        print(f"   Grasp Rate: {grasp_rate:.1f} attempts/episode")
                        
                        last_timesteps = current_timesteps
                
                else:
                    print(f"⏳ Waiting for progress... (Current: {current_timesteps:,})")
            
            # Wait before next check
            print(f"\n⏰ Waiting 30 seconds before next check...")
            time.sleep(30)
            
        except KeyboardInterrupt:
            print("\n⏹️ Monitoring stopped by user")
            break
        except Exception as e:
            print(f"❌ Error during monitoring: {e}")
            time.sleep(10)

def main():
    parser = argparse.ArgumentParser(description="Visual training monitor for Franka Golf RL")
    parser.add_argument("--mode", choices=["check", "watch", "monitor"], default="monitor",
                       help="Mode: check progress, watch episode, or monitor continuously")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to model directory")
    parser.add_argument("--check_interval", type=int, default=50000,
                       help="Steps between progress checks")
    parser.add_argument("--watch_episodes", type=int, default=2,
                       help="Number of episodes to watch per check")
    parser.add_argument("--episode", type=int, default=1,
                       help="Episode number to watch (for watch mode)")
    parser.add_argument("--no_render", action="store_true",
                       help="Disable rendering")
    
    args = parser.parse_args()
    
    if args.mode == "check":
        check_training_progress(args.model_path)
    elif args.mode == "watch":
        watch_episode(args.model_path, args.episode, not args.no_render)
    elif args.mode == "monitor":
        monitor_training(args.model_path, args.check_interval, args.watch_episodes)

if __name__ == "__main__":
    main()

