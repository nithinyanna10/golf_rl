"""
Aggressive PPO agent for Franka Golf RL
Designed for fast, smooth execution like the best submissions
"""

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import safe_mean
from typing import Dict, Any, Optional, Union
import os

from .base_agent import BaseAgent

class AggressivePPOCallback(BaseCallback):
    """Aggressive callback for PPO training with fast learning focus"""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []
        self.training_rewards = []
        self.episode_count = 0
        self.fast_success_count = 0
        
    def _on_step(self) -> bool:
        """Called after each step during training"""
        # Log training info
        if hasattr(self.training_env, 'buf_rews') and len(self.training_env.buf_rews) > 0:
            try:
                mean_reward = safe_mean([ep["r"] for ep in self.training_env.buf_rews])
                self.training_rewards.append(mean_reward)
                
                if self.verbose > 0 and self.n_calls % 500 == 0:  # More frequent logging
                    print(f"⚡ Step {self.n_calls}: Mean reward = {mean_reward:.3f}")
            except (IndexError, KeyError, TypeError):
                pass
        
        return True
    
    def _on_rollout_end(self) -> None:
        """Called at the end of each rollout"""
        self.episode_count += 1
        if self.verbose > 0 and self.episode_count % 5 == 0:  # More frequent logging
            print(f"⚡ Completed {self.episode_count} episodes")

class AggressivePPOAgent(BaseAgent):
    """Aggressive PPO agent with fast learning parameters"""
    
    def __init__(self, action_space, observation_space, **kwargs):
        super().__init__(action_space, observation_space, **kwargs)
        
        # Aggressive PPO parameters for fast learning
        self.learning_rate = kwargs.get('learning_rate', 3e-4)  # Higher learning rate
        self.n_steps = kwargs.get('n_steps', 2048)  # Larger batch size
        self.batch_size = kwargs.get('batch_size', 64)  # Larger batch
        self.n_epochs = kwargs.get('n_epochs', 10)  # More epochs
        self.gamma = kwargs.get('gamma', 0.99)
        self.gae_lambda = kwargs.get('gae_lambda', 0.95)
        self.clip_range = kwargs.get('clip_range', 0.2)
        self.ent_coef = kwargs.get('ent_coef', 0.005)  # Lower exploration for faster convergence
        self.vf_coef = kwargs.get('vf_coef', 0.5)
        self.max_grad_norm = kwargs.get('max_grad_norm', 0.5)
        
        # Environment wrapper
        self.vec_env = None
        self.model = None
        self.callback = None
        
        # Training state
        self.is_trained = False
        self.training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'success_rates': [],
            'training_rewards': []
        }
    
    def create_model(self, env):
        """Create aggressive PPO model"""
        
        # Create vectorized environment with normalization
        self.vec_env = DummyVecEnv([lambda: env])
        self.vec_env = VecNormalize(
            self.vec_env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0
        )
        
        # Create PPO model with aggressive parameters
        self.model = PPO(
            "MlpPolicy",
            self.vec_env,
            learning_rate=self.learning_rate,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            n_epochs=self.n_epochs,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            clip_range=self.clip_range,
            ent_coef=self.ent_coef,
            vf_coef=self.vf_coef,
            max_grad_norm=self.max_grad_norm,
            verbose=1,
            tensorboard_log=None,  # Disable tensorboard logging
            policy_kwargs={
                "net_arch": dict(pi=[512, 512, 256], vf=[512, 512, 256])  # Much larger networks
            }
        )
        
        # Create callback
        self.callback = AggressivePPOCallback(verbose=1)
    
    def train(self, total_timesteps: int = 100000, save_path: Optional[str] = None):
        """Train the aggressive PPO agent"""
        
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")
        
        print(f"⚡ Starting Aggressive PPO training for {total_timesteps} timesteps...")
        print(f"📊 Parameters: LR={self.learning_rate}, n_steps={self.n_steps}, batch_size={self.batch_size}")
        print(f"🧠 Network: 512x512x256 (much larger for better performance)")
        
        # Train the model
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=self.callback,
            progress_bar=True
        )
        
        # Save training history
        if self.callback:
            self.training_history = {
                'episode_rewards': self.callback.episode_rewards.copy(),
                'episode_lengths': self.callback.episode_lengths.copy(),
                'success_rates': self.callback.success_rates.copy(),
                'training_rewards': self.callback.training_rewards.copy()
            }
        
        # Save model
        if save_path:
            self.save(save_path)
        
        self.is_trained = True
        print("⚡ Aggressive PPO training completed!")
    
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Choose action using trained PPO model"""
        
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Normalize observation if using VecNormalize
        if self.vec_env and hasattr(self.vec_env, 'normalize_obs'):
            observation = self.vec_env.normalize_obs(observation)
        
        # Get action from model
        action, _ = self.model.predict(observation, deterministic=deterministic)
        
        return action
    
    def save(self, path: str):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        # Create directory if it doesn't exist
        os.makedirs(path, exist_ok=True)
        
        # Save model
        model_path = os.path.join(path, "aggressive_ppo_model")
        self.model.save(model_path)
        
        # Save environment normalization
        if self.vec_env:
            env_path = os.path.join(path, "vec_normalize")
            self.vec_env.save(env_path)
        
        # Save training history
        history_path = os.path.join(path, "training_history.npz")
        np.savez(
            history_path,
            episode_rewards=np.array(self.training_history['episode_rewards']),
            episode_lengths=np.array(self.training_history['episode_lengths']),
            success_rates=np.array(self.training_history['success_rates']),
            training_rewards=np.array(self.training_history['training_rewards'])
        )
        
        print(f"💾 Aggressive model saved to {path}")
    
    def load(self, path: str, env=None):
        """Load a trained model"""
        model_path = os.path.join(path, "aggressive_ppo_model")
        env_path = os.path.join(path, "vec_normalize")
        history_path = os.path.join(path, "training_history.npz")
        
        # Load model
        self.model = PPO.load(model_path)
        
        # Load environment normalization if environment is provided
        if env is not None and os.path.exists(env_path):
            # Create vectorized environment first
            if self.vec_env is None:
                self.vec_env = DummyVecEnv([lambda: env])
                self.vec_env = VecNormalize(
                    self.vec_env,
                    norm_obs=True,
                    norm_reward=True,
                    clip_obs=10.0,
                    clip_reward=10.0
                )
            # Load the saved normalization
            self.vec_env = VecNormalize.load(env_path, self.vec_env)
        
        # Load training history
        if os.path.exists(history_path):
            history_data = np.load(history_path)
            self.training_history = {
                'episode_rewards': history_data['episode_rewards'].tolist(),
                'episode_lengths': history_data['episode_lengths'].tolist(),
                'success_rates': history_data['success_rates'].tolist(),
                'training_rewards': history_data['training_rewards'].tolist()
            }
        
        self.is_trained = True
        print(f"📂 Aggressive model loaded from {path}")
    
    def get_info(self) -> Dict[str, Any]:
        """Get agent information"""
        info = super().get_info()
        info.update({
            "agent_type": "AggressivePPOAgent",
            "is_trained": self.is_trained,
            "learning_rate": self.learning_rate,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "clip_range": self.clip_range,
            "ent_coef": self.ent_coef
        })
        
        if self.training_history['episode_rewards']:
            info.update({
                "avg_training_reward": np.mean(self.training_history['episode_rewards']),
                "best_training_reward": np.max(self.training_history['episode_rewards']),
                "training_episodes": len(self.training_history['episode_rewards'])
            })
        
        return info
    
    def get_training_history(self) -> Dict[str, list]:
        """Get training history for visualization"""
        return self.training_history.copy()
