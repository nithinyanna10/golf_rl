"""
Environment wrapper for Franka Golf RL
Adds observation preprocessing, reward shaping, and episode tracking
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional
import time

from .observation_parser import ObservationParser

class FrankaGolfWrapper(gym.Wrapper):
    """Wrapper for Franka Golf environment with preprocessing and reward shaping"""
    
    def __init__(self, env, reward_shaping: bool = True, normalize_obs: bool = True):
        super().__init__(env)
        
        self.reward_shaping = reward_shaping
        self.normalize_obs = normalize_obs
        self.parser = ObservationParser()
        
        # Episode tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []
        self.episode_reward = 0
        self.episode_steps = 0
        self.episode_start_time = None
        
        # Reward shaping parameters
        self.prev_ball_hole_dist = None
        self.prev_ee_club_dist = None
        self.grasp_reward_given = False
        self.hit_reward_given = False
        
        # Observation normalization
        self.obs_mean = None
        self.obs_std = None
        self.obs_running_mean = None
        self.obs_running_var = None
        self.obs_count = 0
        
        # Action normalization
        self.action_mean = np.zeros(7)
        self.action_std = np.ones(7)
    
    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and episode tracking"""
        obs, info = self.env.reset(**kwargs)
        
        # Reset episode tracking
        self.episode_reward = 0
        self.episode_steps = 0
        self.episode_start_time = time.time()
        
        # Reset reward shaping
        self.prev_ball_hole_dist = None
        self.prev_ee_club_dist = None
        self.grasp_reward_given = False
        self.hit_reward_given = False
        
        # Initialize distances
        distances = self.parser.get_distances(obs)
        self.prev_ball_hole_dist = distances['ball_to_hole']
        self.prev_ee_club_dist = distances['ee_to_club']
        
        # Preprocess observation
        processed_obs = self._preprocess_observation(obs)
        
        return processed_obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Step environment with reward shaping and observation preprocessing"""
        
        # Normalize action if needed
        if self.normalize_obs:
            action = self._normalize_action(action)
        
        # Step environment
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Update episode tracking
        self.episode_reward += reward
        self.episode_steps += 1
        
        # Apply reward shaping
        if self.reward_shaping:
            reward = self._apply_reward_shaping(obs, reward, info)
        
        # Preprocess observation
        processed_obs = self._preprocess_observation(obs)
        
        # Update episode info
        info['episode_reward'] = self.episode_reward
        info['episode_steps'] = self.episode_steps
        info['episode_time'] = time.time() - self.episode_start_time
        
        # Check if episode is done
        if terminated or truncated:
            self._on_episode_end(info)
        
        return processed_obs, reward, terminated, truncated, info
    
    def _preprocess_observation(self, obs: np.ndarray) -> np.ndarray:
        """Preprocess observation for better learning"""
        
        # Parse observation
        obs_components = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        # Create enhanced observation
        enhanced_obs = np.concatenate([
            obs,  # Original observation (31)
            np.array([distances['ee_to_club']]),  # Distance features (1)
            np.array([distances['ball_to_hole']]),  # (1)
            np.array([distances['club_to_ball']]),  # (1)
            np.array([distances['ee_to_ball']]),  # (1)
            np.array([progress['grasp_progress']]),  # Progress features (1)
            np.array([progress['ball_progress']]),  # (1)
            np.array([progress['is_grasped']]),  # (1)
            np.array([progress['ball_in_hole']]),  # (1)
        ])
        
        # Normalize observation if enabled
        if self.normalize_obs:
            enhanced_obs = self._normalize_observation(enhanced_obs)
        
        return enhanced_obs
    
    def _normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """Normalize observation using running statistics"""
        
        if self.obs_running_mean is None:
            self.obs_running_mean = np.zeros_like(obs)
            self.obs_running_var = np.ones_like(obs)
        
        # Update running statistics
        self.obs_count += 1
        delta = obs - self.obs_running_mean
        self.obs_running_mean += delta / self.obs_count
        delta2 = obs - self.obs_running_mean
        self.obs_running_var += delta * delta2
        
        # Compute normalized observation
        obs_std = np.sqrt(self.obs_running_var / self.obs_count) + 1e-8
        normalized_obs = (obs - self.obs_running_mean) / obs_std
        
        # Clip to prevent extreme values
        normalized_obs = np.clip(normalized_obs, -10, 10)
        
        return normalized_obs
    
    def _normalize_action(self, action: np.ndarray) -> np.ndarray:
        """Normalize action to environment range"""
        # The environment expects actions in [-1, 1], so we just clip
        return np.clip(action, -1, 1)
    
    def _apply_reward_shaping(self, obs: np.ndarray, original_reward: float, info: Dict[str, Any]) -> float:
        """Apply reward shaping to improve learning"""
        
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        shaped_reward = original_reward
        
        # Distance-based shaping
        if self.prev_ball_hole_dist is not None:
            ball_hole_improvement = self.prev_ball_hole_dist - distances['ball_to_hole']
            shaped_reward += 2.0 * ball_hole_improvement  # Encourage moving ball toward hole
        
        if self.prev_ee_club_dist is not None:
            ee_club_improvement = self.prev_ee_club_dist - distances['ee_to_club']
            shaped_reward += 1.0 * ee_club_improvement  # Encourage moving toward club
        
        # Grasp reward
        if progress['is_grasped'] and not self.grasp_reward_given:
            shaped_reward += 10.0  # Bonus for successful grasp
            self.grasp_reward_given = True
        
        # Hit reward (simplified - when ball moves significantly)
        if self.grasp_reward_given and not self.hit_reward_given:
            ball_movement = abs(self.prev_ball_hole_dist - distances['ball_to_hole'])
            if ball_movement > 0.1:  # Significant ball movement
                shaped_reward += 5.0  # Bonus for hitting ball
                self.hit_reward_given = True
        
        # Success bonus
        if info.get('success', False):
            shaped_reward += 50.0  # Large bonus for task completion
        
        # Update previous distances
        self.prev_ball_hole_dist = distances['ball_to_hole']
        self.prev_ee_club_dist = distances['ee_to_club']
        
        return shaped_reward
    
    def _on_episode_end(self, info: Dict[str, Any]):
        """Handle episode end"""
        
        # Record episode statistics
        self.episode_rewards.append(self.episode_reward)
        self.episode_lengths.append(self.episode_steps)
        self.success_rates.append(info.get('success', False))
        
        # Print episode summary
        print(f"Episode ended: Reward = {self.episode_reward:.2f}, "
              f"Steps = {self.episode_steps}, Success = {info.get('success', False)}")
    
    def get_episode_stats(self) -> Dict[str, Any]:
        """Get episode statistics"""
        if not self.episode_rewards:
            return {}
        
        return {
            'episode_rewards': self.episode_rewards.copy(),
            'episode_lengths': self.episode_lengths.copy(),
            'success_rates': self.success_rates.copy(),
            'avg_reward': np.mean(self.episode_rewards),
            'avg_length': np.mean(self.episode_lengths),
            'success_rate': np.mean(self.success_rates),
            'best_reward': np.max(self.episode_rewards),
            'total_episodes': len(self.episode_rewards)
        }
    
    def get_observation_space(self) -> spaces.Box:
        """Get the enhanced observation space"""
        # Enhanced observation: original (31) + distances (4) + progress (4) = 39
        return spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(39,), 
            dtype=np.float32
        )
