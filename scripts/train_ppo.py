#!/usr/bin/env python3
"""
PPO Training Script for Franka Golf RL
Includes real-time visualization and monitoring
"""

import numpy as np
import time
import argparse
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import threading
import queue

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from sai_rl import SAIClient
from agents.ppo_agent import PPOAgent
from environment.env_wrapper import FrankaGolfWrapper

class TrainingVisualizer:
    """Real-time training visualizer"""
    
    def __init__(self):
        self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.suptitle('PPO Training Progress - Franka Golf RL', fontsize=16)
        
        # Initialize plots
        self.reward_line, = self.axes[0, 0].plot([], [], 'b-', label='Episode Reward')
        self.avg_reward_line, = self.axes[0, 0].plot([], [], 'r-', label='Avg Reward')
        self.axes[0, 0].set_title('Training Rewards')
        self.axes[0, 0].set_xlabel('Episode')
        self.axes[0, 0].set_ylabel('Reward')
        self.axes[0, 0].legend()
        self.axes[0, 0].grid(True)
        
        self.length_line, = self.axes[0, 1].plot([], [], 'g-', label='Episode Length')
        self.avg_length_line, = self.axes[0, 1].plot([], [], 'orange', label='Avg Length')
        self.axes[0, 1].set_title('Episode Lengths')
        self.axes[0, 1].set_xlabel('Episode')
        self.axes[0, 1].set_ylabel('Steps')
        self.axes[0, 1].legend()
        self.axes[0, 1].grid(True)
        
        self.success_line, = self.axes[1, 0].plot([], [], 'purple', label='Success Rate')
        self.axes[1, 0].set_title('Success Rate')
        self.axes[1, 0].set_xlabel('Episode')
        self.axes[1, 0].set_ylabel('Success Rate')
        self.axes[1, 0].legend()
        self.axes[1, 0].grid(True)
        self.axes[1, 0].set_ylim(0, 1)
        
        # Text display for current stats
        self.stats_text = self.axes[1, 1].text(0.1, 0.8, '', transform=self.axes[1, 1].transAxes, 
                                               fontsize=10, verticalalignment='top')
        self.axes[1, 1].set_title('Current Statistics')
        self.axes[1, 1].axis('off')
        
        # Data storage
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []
        self.episodes = []
        
        # Animation
        self.ani = None
        
    def update_plots(self, frame):
        """Update plots with new data"""
        if not self.episodes:
            return self.reward_line, self.avg_reward_line, self.length_line, self.avg_length_line, self.success_line, self.stats_text
        
        # Update reward plot
        self.reward_line.set_data(self.episodes, self.episode_rewards)
        if len(self.episode_rewards) > 10:
            avg_rewards = [np.mean(self.episode_rewards[max(0, i-10):i+1]) for i in range(len(self.episode_rewards))]
            self.avg_reward_line.set_data(self.episodes, avg_rewards)
        
        # Update length plot
        self.length_line.set_data(self.episodes, self.episode_lengths)
        if len(self.episode_lengths) > 10:
            avg_lengths = [np.mean(self.episode_lengths[max(0, i-10):i+1]) for i in range(len(self.episode_lengths))]
            self.avg_length_line.set_data(self.episodes, avg_lengths)
        
        # Update success rate plot
        if len(self.success_rates) > 10:
            window_success = [np.mean(self.success_rates[max(0, i-10):i+1]) for i in range(len(self.success_rates))]
            self.success_line.set_data(self.episodes, window_success)
        
        # Update statistics text
        if self.episode_rewards:
            stats = f"Episodes: {len(self.episodes)}\n"
            stats += f"Avg Reward: {np.mean(self.episode_rewards):.2f}\n"
            stats += f"Best Reward: {np.max(self.episode_rewards):.2f}\n"
            stats += f"Avg Length: {np.mean(self.episode_lengths):.1f}\n"
            stats += f"Success Rate: {np.mean(self.success_rates):.1%}\n"
            stats += f"Recent Success: {np.mean(self.success_rates[-10:]):.1%}"
            self.stats_text.set_text(stats)
        
        # Auto-scale axes
        for ax in self.axes.flat:
            ax.relim()
            ax.autoscale_view()
        
        return self.reward_line, self.avg_reward_line, self.length_line, self.avg_length_line, self.success_line, self.stats_text
    
    def add_data(self, episode, reward, length, success):
        """Add new training data"""
        self.episodes.append(episode)
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        self.success_rates.append(success)
    
    def start_animation(self):
        """Start the animation"""
        self.ani = FuncAnimation(self.fig, self.update_plots, interval=1000, blit=True)
        plt.show(block=False)
    
    def close(self):
        """Close the visualizer"""
        if self.ani:
            self.ani.event_source.stop()
        plt.close(self.fig)

def train_ppo_with_visualization(
    total_timesteps: int = 100000,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    save_path: str = "experiments/ppo_model",
    render_training: bool = False
):
    """Train PPO agent with real-time visualization"""
    
    print("🚀 Starting PPO Training with Visualization")
    print("=" * 50)
    
    # Create environment
    print("📡 Connecting to SAI...")
    sai = SAIClient("FrankaIkGolfCourseEnv-v0")
    
    print("🏌️ Creating environment...")
    env = sai.make_env(render_mode="human" if render_training else "rgb_array", hide_overlay=False)
    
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
    
    # Create visualizer
    print("📊 Setting up visualization...")
    visualizer = TrainingVisualizer()
    visualizer.start_animation()
    
    # Training loop with visualization
    print(f"🎯 Starting training for {total_timesteps} timesteps...")
    
    try:
        # Start training in a separate thread
        training_thread = threading.Thread(
            target=ppo_agent.train,
            args=(total_timesteps, save_path)
        )
        training_thread.start()
        
        # Monitor training progress
        last_episode_count = 0
        while training_thread.is_alive():
            # Get current episode stats
            stats = wrapped_env.get_episode_stats()
            
            if stats and len(stats['episode_rewards']) > last_episode_count:
                # Add new episodes to visualizer
                for i in range(last_episode_count, len(stats['episode_rewards'])):
                    visualizer.add_data(
                        episode=i + 1,
                        reward=stats['episode_rewards'][i],
                        length=stats['episode_lengths'][i],
                        success=stats['success_rates'][i]
                    )
                
                last_episode_count = len(stats['episode_rewards'])
                
                # Print progress
                print(f"Episode {last_episode_count}: "
                      f"Reward = {stats['episode_rewards'][-1]:.2f}, "
                      f"Length = {stats['episode_lengths'][-1]}, "
                      f"Success = {stats['success_rates'][-1]}")
            
            time.sleep(1)  # Update every second
        
        # Wait for training to complete
        training_thread.join()
        
        print("✅ Training completed!")
        
        # Final statistics
        final_stats = wrapped_env.get_episode_stats()
        if final_stats:
            print("\n📊 Final Training Statistics:")
            print(f"  Total Episodes: {final_stats['total_episodes']}")
            print(f"  Average Reward: {final_stats['avg_reward']:.2f}")
            print(f"  Best Reward: {final_stats['best_reward']:.2f}")
            print(f"  Average Length: {final_stats['avg_length']:.1f}")
            print(f"  Success Rate: {final_stats['success_rate']:.1%}")
        
        # Save final plot
        plt.savefig(f"{save_path}/training_plot.png", dpi=300, bbox_inches='tight')
        print(f"📈 Training plot saved to {save_path}/training_plot.png")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        visualizer.close()
        wrapped_env.close()
        env.close()
        print("🧹 Cleanup completed")

def main():
    parser = argparse.ArgumentParser(description="Train PPO agent for Franka Golf RL")
    parser.add_argument("--timesteps", type=int, default=100000, help="Total training timesteps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--n_steps", type=int, default=2048, help="PPO n_steps")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--n_epochs", type=int, default=10, help="PPO n_epochs")
    parser.add_argument("--save_path", type=str, default="experiments/ppo_model", help="Save path")
    parser.add_argument("--render", action="store_true", help="Render training episodes")
    
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_path, exist_ok=True)
    
    # Start training
    train_ppo_with_visualization(
        total_timesteps=args.timesteps,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        save_path=args.save_path,
        render_training=args.render
    )

if __name__ == "__main__":
    main()
