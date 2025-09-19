"""
Balanced Smooth Environment Wrapper for Franka Golf RL
Designed for smooth but effective movements - not too fast, not too slow
With 7 critical fixes for reliable grasping
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Any, Optional
import math

from .observation_parser import ObservationParser

class BalancedSmoothFrankaGolfWrapper(gym.Wrapper):
    """
    Balanced smooth wrapper with 7 critical fixes:
    1. Much smaller action deltas + near/far scaling
    2. Action low-pass filtering (prevents IK whiplash)
    3. Gripper hysteresis + latch (no flapping)
    4. Auto-lift bias after grasp (prevents drops)
    5. Fix early termination conditions
    6. Turn off reward clipping for debugging
    7. Tiny Stage-A shaping rewards
    """
    
    def __init__(self, env, **kwargs):
        super().__init__(env)
        
        # Initialize observation parser
        self.parser = ObservationParser()
        
        # Training state tracking
        self.episode_count = 0
        self.total_steps = 0
        self.episode_reward = 0.0
        self.episode_length = 0
        
        # FIX 1: Much smaller action scaling parameters
        self.POS_FAR = 0.030   # m/step when far from grip (> 8 cm)
        self.POS_NEAR = 0.006  # m/step when near grip (<= 8 cm)
        self.ROT_SCALE = 0.030 # rad/step
        self.DIST_NEAR = 0.08  # 8 cm threshold
        
        # FIX 2: Action smoothing parameters
        self.ALPHA = 0.2  # Smoothing factor (0.0=no smoothing, 1.0=full smoothing)
        self.MAX_STEP = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 2.0])  # Max step-to-step change
        self.prev_action = None
        
        # FIX 3: Gripper state tracking
        self.gripper_state = 1.0  # 1.0 = open, -1.0 = closed
        self.latched = False
        self.latch_steps = 0
        self.two_finger_contact = False
        
        # FIX 4: Auto-lift bias
        self.lift_counter = 0
        self.grasped_this_episode = False
        
        # FIX 5: Proper termination tracking
        self.consecutive_grasp_steps = 0
        self.episode_success = False
        
        # Performance tracking
        self.best_reward = -float('inf')
        self.success_count = 0
        self.grasp_count = 0
        self.hit_count = 0
        self.smooth_movement_count = 0
        self.progress_count = 0
        
        # Movement tracking
        self.last_ee_pos = None
        self.last_velocity = None
        self.closest_distance_to_club = float('inf')
        self.closest_distance_to_ball = float('inf')
        
        # Update observation space
        self._update_observation_space()
        
        print(f"⚖️ Balanced Smooth Franka Golf Wrapper initialized (with 7 fixes)")
        print(f"📊 Observation space: {self.observation_space.shape}")
        print(f"🎮 Action space: {self.action_space.shape}")
        print(f"⚙️ Action scaling: Far={self.POS_FAR}m, Near={self.POS_NEAR}m")
        print(f"🔄 Action smoothing: Alpha={self.ALPHA}")
        print(f"🎯 Gripper hysteresis: Open/Close thresholds")
    
    def _update_observation_space(self):
        """Update observation space to include enhanced features"""
        
        # Base observation: 31 dimensions
        base_obs_dim = 31
        
        # Enhanced features:
        # - Distance features (4)
        # - Progress indicators (4) 
        # - Velocity features (3)
        # - Relative positions (6)
        # - Task state indicators (3)
        # - Progress tracking (2)
        enhanced_features = 4 + 4 + 3 + 6 + 3 + 2
        
        total_obs_dim = base_obs_dim + enhanced_features
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_obs_dim,),
            dtype=np.float32
        )
    
    def _scale_action(self, action: np.ndarray, ee_pos: np.ndarray, grip_pos: np.ndarray) -> np.ndarray:
        """FIX 1: Scale action based on distance to grip with much smaller deltas"""
        
        # Calculate distance to grip
        d = float(np.linalg.norm(ee_pos - grip_pos))
        
        # Choose position scale based on distance
        pos_scale = self.POS_NEAR if d <= self.DIST_NEAR else self.POS_FAR
        
        # Scale the action
        out = action.copy()
        out[0:3] *= pos_scale  # Position actions
        out[3:6] *= self.ROT_SCALE  # Rotation actions
        
        # Gripper logic with hysteresis (FIX 3)
        raw_a6 = action[6]
        if raw_a6 > 0.20:  # OPEN_T
            self.gripper_state = 1.0  # Open
        elif raw_a6 < -0.20:  # CLOSE_T
            self.gripper_state = -1.0  # Close
        
        # Apply gripper latch if needed
        if self.latched:
            out[6] = -1.0  # Keep closed
            self.latch_steps -= 1
            if self.latch_steps <= 0:
                self.latched = False
        else:
            out[6] = self.gripper_state
        
        return out
    
    def _smooth_action(self, scaled_action: np.ndarray) -> np.ndarray:
        """FIX 2: Apply action low-pass filtering to prevent IK whiplash"""
        
        if self.prev_action is None:
            # First step: no smoothing
            self.prev_action = scaled_action.copy()
            return scaled_action
        
        # Apply low-pass filter
        a_smoothed = (1 - self.ALPHA) * self.prev_action + self.ALPHA * scaled_action
        
        # Clamp step-to-step change
        a_smoothed = np.clip(a_smoothed, 
                            self.prev_action - self.MAX_STEP, 
                            self.prev_action + self.MAX_STEP)
        
        # Update previous action
        self.prev_action = a_smoothed.copy()
        
        return a_smoothed
    
    def _apply_auto_lift_bias(self, action: np.ndarray) -> np.ndarray:
        """FIX 4: Auto-lift bias right after grasp to prevent instant drops"""
        
        if self.grasped_this_episode and self.lift_counter < 10:
            action[2] += 0.012  # +Z bias for ~10 steps
            self.lift_counter += 1
        
        return action
    
    def _preprocess_observation(self, obs: np.ndarray) -> np.ndarray:
        """Enhanced observation preprocessing with progress tracking"""
        
        # Parse base observation
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        # Get joint velocities (indices 9-17 in original obs)
        joint_velocities = obs[9:18]
        
        # Calculate relative positions
        ee_pos = parsed.joint_positions[:3]  # End-effector position from joint positions
        club_pos = parsed.club_position
        ball_pos = parsed.ball_position
        hole_pos = parsed.hole_position
        
        # Relative positions (normalized)
        ee_to_club_rel = club_pos - ee_pos
        ee_to_ball_rel = ball_pos - ee_pos
        ball_to_hole_rel = hole_pos - ball_pos
        
        # Calculate smoothness indicators
        current_velocity = np.linalg.norm(joint_velocities[:7])
        smoothness_score = 0.0
        
        if self.last_velocity is not None:
            # Reward for consistent velocity (not too fast, not too slow)
            velocity_change = abs(current_velocity - self.last_velocity)
            if velocity_change < 0.3 and 0.1 < current_velocity < 1.0:
                smoothness_score = 1.0
        
        # Track progress
        self.closest_distance_to_club = min(self.closest_distance_to_club, distances['ee_to_club'])
        self.closest_distance_to_ball = min(self.closest_distance_to_ball, distances['ee_to_ball'])
        
        # Enhanced features
        enhanced_features = [
            # Distance features (normalized)
            distances['ee_to_club'],
            distances['ball_to_hole'],
            distances['club_to_ball'],
            distances['ee_to_ball'],
            
            # Progress indicators
            progress['grasp_progress'],
            progress['ball_progress'],
            progress['is_grasped'],
            progress['ball_in_hole'],
            
            # Velocity features (magnitude and direction)
            current_velocity,  # Current arm velocity magnitude
            np.linalg.norm(joint_velocities[7:]),  # Gripper velocity magnitude
            np.mean(np.abs(joint_velocities)),     # Average velocity
            
            # Relative positions (normalized)
            ee_to_club_rel[0], ee_to_club_rel[1], ee_to_club_rel[2],
            ee_to_ball_rel[0], ee_to_ball_rel[1], ee_to_ball_rel[2],
            
            # Task state indicators
            float(progress['is_grasped']),
            float(progress['ball_in_hole']),
            float(self.episode_length / 300.0),  # Episode progress (300 step limit)
            
            # Progress tracking
            smoothness_score,  # Smoothness indicator
            float(self.episode_length / 100.0),  # Progress indicator
        ]
        
        # Update tracking
        self.last_ee_pos = ee_pos.copy()
        self.last_velocity = current_velocity
        
        # Normalize enhanced features
        enhanced_features = np.array(enhanced_features, dtype=np.float32)
        
        # Clip extreme values
        enhanced_features = np.clip(enhanced_features, -10.0, 10.0)
        
        # Concatenate with original observation
        enhanced_obs = np.concatenate([obs, enhanced_features])
        
        return enhanced_obs
    
    def _apply_stage_a_rewards(self, reward: float, obs: np.ndarray, info: Dict) -> float:
        """FIX 7: Tiny Stage-A shaping rewards to break out of -10 trap"""
        
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        # Get positions for reward calculation
        ee_pos = parsed.joint_positions[:3]
        club_pos = parsed.club_position
        
        # Calculate grasp-related metrics
        d = distances['ee_to_club']  # Distance to grip
        
        # Orientation alignment (simplified)
        if np.linalg.norm(ee_pos - club_pos) < 0.2:  # Only when close
            align = 0.5  # Simplified alignment score
        else:
            align = 0.0
        
        # Contact detection (simplified)
        contact = 1.0 if progress['is_grasped'] else 0.0
        
        # Grasp detection
        grasped = 1.0 if progress['is_grasped'] else 0.0
        
        # Lift detection (simplified)
        lifted = 1.0 if (grasped and club_pos[2] > 0.03) else 0.0
        
        # Stage-A reward formula (small but effective)
        r_extra = (
            1.2 * (1.0 / (1e-3 + d))     # Distance attractor
            + 0.2 * align                 # Orientation alignment
            + 0.5 * contact               # Both-finger contact
            + 1.0 * grasped               # Binary grasp
            + 0.5 * lifted                # Lifted a bit
        )
        
        # Update consecutive grasp tracking (FIX 5)
        if grasped:
            self.consecutive_grasp_steps += 1
            if not self.grasped_this_episode:
                self.grasped_this_episode = True
                self.grasp_count += 1
        else:
            self.consecutive_grasp_steps = 0
        
        # Check for grasp latch trigger (FIX 3)
        if contact and not self.latched:
            self.latched = True
            self.latch_steps = 30  # Keep closed for 30 steps
        
        return reward + r_extra
    
    def reset(self, **kwargs):
        """Reset environment and wrapper state"""
        
        obs, info = self.env.reset(**kwargs)
        
        # Reset episode state
        self.episode_reward = 0.0
        self.episode_length = 0
        self.consecutive_grasp_steps = 0
        self.episode_success = False
        
        # Reset gripper state (FIX 3)
        self.gripper_state = 1.0
        self.latched = False
        self.latch_steps = 0
        self.two_finger_contact = False
        
        # Reset auto-lift bias (FIX 4)
        self.lift_counter = 0
        self.grasped_this_episode = False
        
        # Reset action smoothing (FIX 2)
        self.prev_action = None
        
        # Reset movement tracking
        self.last_ee_pos = None
        self.last_velocity = None
        self.closest_distance_to_club = float('inf')
        self.closest_distance_to_ball = float('inf')
        
        # Preprocess observation
        enhanced_obs = self._preprocess_observation(obs)
        
        return enhanced_obs, info
    
    def step(self, action):
        """Take step with all 7 fixes applied"""
        
        # Get current positions for action scaling
        obs_components = self.parser.parse(self.last_obs if hasattr(self, 'last_obs') else np.zeros(31))
        ee_pos = obs_components.joint_positions[:3]
        club_pos = obs_components.club_position
        
        # FIX 1: Scale action based on distance to grip
        scaled_action = self._scale_action(action, ee_pos, club_pos)
        
        # FIX 2: Apply action smoothing
        smoothed_action = self._smooth_action(scaled_action)
        
        # FIX 4: Apply auto-lift bias if recently grasped
        final_action = self._apply_auto_lift_bias(smoothed_action)
        
        # Take step with processed action
        obs, reward, terminated, truncated, info = self.env.step(final_action)
        
        # Store observation for next step
        self.last_obs = obs.copy()
        
        # Update episode tracking
        self.episode_reward += reward
        self.episode_length += 1
        self.total_steps += 1
        
        # FIX 7: Apply Stage-A reward shaping
        shaped_reward = self._apply_stage_a_rewards(reward, obs, info)
        
        # Preprocess observation
        enhanced_obs = self._preprocess_observation(obs)
        
        # Update best reward
        if shaped_reward > self.best_reward:
            self.best_reward = shaped_reward
        
        # FIX 5: Proper termination conditions
        # Only terminate when:
        # 1. Environment says terminated or truncated, OR
        # 2. Stage-A success: grasped for 30 consecutive steps, OR
        # 3. Step >= 300 (Stage-A)
        
        if self.consecutive_grasp_steps >= 30:
            terminated = True
            self.episode_success = True
            info['success'] = True
            self.success_count += 1
        
        if self.episode_length >= 300:
            truncated = True
        
        # Episode end handling
        if terminated or truncated:
            self.episode_count += 1
            
            # Log episode statistics with termination reason
            if self.episode_count % 10 == 0:
                success_rate = self.success_count / max(1, self.episode_count)
                grasp_rate = self.grasp_count / max(1, self.episode_count)
                hit_rate = self.hit_count / max(1, self.episode_count)
                smooth_rate = self.smooth_movement_count / max(1, self.total_steps)
                progress_rate = self.progress_count / max(1, self.total_steps)
                
                termination_reason = "success" if self.episode_success else "timeout" if truncated else "env"
                
                print(f"⚖️ Episode {self.episode_count}: "
                      f"Reward={self.episode_reward:.2f}, "
                      f"Length={self.episode_length}, "
                      f"Term={termination_reason}, "
                      f"Success={success_rate:.2%}, "
                      f"Grasp={grasp_rate:.2%}, "
                      f"Hit={hit_rate:.2%}, "
                      f"Smooth={smooth_rate:.2%}, "
                      f"Progress={progress_rate:.2%}")
        
        return enhanced_obs, shaped_reward, terminated, truncated, info
    
    def get_observation_space(self):
        """Get the enhanced observation space"""
        return self.observation_space
    
    def get_info(self) -> Dict[str, Any]:
        """Get wrapper information"""
        return {
            "wrapper_type": "BalancedSmoothFrankaGolfWrapper",
            "episode_count": self.episode_count,
            "total_steps": self.total_steps,
            "best_reward": self.best_reward,
            "success_count": self.success_count,
            "grasp_count": self.grasp_count,
            "hit_count": self.hit_count,
            "smooth_movement_count": self.smooth_movement_count,
            "progress_count": self.progress_count,
            "observation_space": self.observation_space.shape,
            "action_scaling": {
                "pos_far": self.POS_FAR,
                "pos_near": self.POS_NEAR,
                "rot_scale": self.ROT_SCALE,
                "dist_near": self.DIST_NEAR
            },
            "smoothing": {
                "alpha": self.ALPHA,
                "max_step": self.MAX_STEP.tolist()
            }
        }
