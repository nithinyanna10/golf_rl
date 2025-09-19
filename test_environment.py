#!/usr/bin/env python3
"""
Basic environment test for Franka Golf RL
"""

import numpy as np
from sai_rl import SAIClient

def test_environment():
    """Test the Franka Golf environment setup"""
    print("🚀 Testing Franka Golf Environment Setup...")
    
    try:
        # Create SAI client
        print("📡 Connecting to SAI...")
        sai = SAIClient("FrankaIkGolfCourseEnv-v0")
        
        # Create environment
        print("🏌️ Creating environment...")
        env = sai.make_env(render_mode="human", hide_overlay=False)
        
        print(f"✅ Environment created successfully!")
        print(f"📊 Action space: {env.action_space}")
        print(f"👁️ Observation space: {env.observation_space}")
        print(f"📏 Action space shape: {env.action_space.shape}")
        print(f"📏 Observation space shape: {env.observation_space.shape}")
        
        # Test a few steps
        print("\n🎯 Testing environment interaction...")
        obs, info = env.reset()
        print(f"📊 Initial observation shape: {obs.shape}")
        print(f"📊 Initial observation: {obs}")
        
        # Take a few random actions
        for step in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step {step + 1}: Reward = {reward:.3f}, Terminated = {terminated}, Truncated = {truncated}")
            print(f"  Action: {action}")
            print(f"  Info: {info}")
            
            if terminated or truncated:
                print("Episode ended!")
                break
        
        env.close()
        print("✅ Environment test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during environment test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_environment()
