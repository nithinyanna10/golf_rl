#!/usr/bin/env python3
"""
Aggressive Grasp Wrapper
Very strong grasping incentives with penalties for not grasping
"""

import numpy as np
import gymnasium as gym
from typing import Dict, Tuple, Any
from gymnasium import spaces

from environment.improved_grasp_wrapper import ImprovedGraspWrapper
from environment.observation_parser import ObservationParser

class AggressiveGraspWrapper(ImprovedGraspWrapper):
    """
    Aggressive wrapper with very strong grasping incentives
    """
    
    def __init__(self, env):
        super().__init__(env)
        
        # Even more aggressive grasping parameters
        self.GRASP_DISTANCE_THRESHOLD = 0.03  # 3cm - very close threshold
        self.GRASP_REWARD_MULTIPLIER = 10.0   # 10x stronger grasp rewards
        self.APPROACH_REWARD_MULTIPLIER = 3.0 # 3x stronger approach rewards
        self.GRIPPER_CLOSE_BONUS = 5.0        # 5x stronger gripper close bonus
        self.NO_GRASP_PENALTY = -2.0          # Penalty for not grasping when close
        self.GRIPPER_OPEN_PENALTY = -1.0      # Penalty for keeping gripper open when close
        
        # Aggressive state tracking
        self.steps_close_without_grasp = 0
        self.max_steps_close = 50  # Max steps to stay close without grasping
        
        print("🔥 Aggressive Grasp Wrapper initialized (very strong grasping incentives)")
    
    def _apply_stage_a_rewards(self, reward: float, obs: np.ndarray, info: Dict) -> float:
        """Aggressive Stage-A rewards with penalties for not grasping"""
        
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        # Get positions for reward calculation
        ee_pos = parsed.joint_positions[:3]
        club_pos = parsed.club_position
        
        # Calculate grasp-related metrics
        d = distances['ee_to_club']  # Distance to grip
        
        # Very aggressive distance-based rewards
        if d < self.GRASP_DISTANCE_THRESHOLD:
            # Very close to club - very strong attraction
            distance_reward = self.APPROACH_REWARD_MULTIPLIER * (1.0 / (1e-3 + d))
            self.close_to_club = True
            self.steps_close_without_grasp += 1
        else:
            # Normal distance attraction
            distance_reward = 1.0 / (1e-3 + d)
            self.close_to_club = False
            self.steps_close_without_grasp = 0
        
        # Enhanced orientation alignment
        if d < 0.10:  # Within 10cm
            align = 1.0  # Very strong alignment reward
        elif d < 0.20:  # Within 20cm
            align = 0.6  # Medium alignment reward
        else:
            align = 0.0
        
        # Enhanced contact detection
        contact = 2.0 if progress['is_grasped'] else 0.0  # 2x stronger contact reward
        
        # Very strong grasp detection
        grasped = self.GRASP_REWARD_MULTIPLIER if progress['is_grasped'] else 0.0
        
        # Enhanced lift detection
        lifted = 3.0 if (progress['is_grasped'] and club_pos[2] > 0.03) else 0.0
        
        # Aggressive gripper close bonus
        gripper_close_bonus = 0.0
        if self.close_to_club and self.gripper_state < 0:  # Gripper is closed
            gripper_close_bonus = self.GRIPPER_CLOSE_BONUS
            if not self.gripper_closed_near_club:
                self.grasp_attempts += 1
                self.gripper_closed_near_club = True
                self.last_grasp_attempt_step = self.episode_length
        
        # NEW: Penalty for not grasping when close
        no_grasp_penalty = 0.0
        if self.close_to_club and not progress['is_grasped']:
            no_grasp_penalty = self.NO_GRASP_PENALTY * (self.steps_close_without_grasp / 10.0)
        
        # NEW: Penalty for keeping gripper open when close
        gripper_open_penalty = 0.0
        if self.close_to_club and self.gripper_state > 0:  # Gripper is open
            gripper_open_penalty = self.GRIPPER_OPEN_PENALTY
        
        # NEW: Time pressure penalty
        time_pressure_penalty = 0.0
        if self.steps_close_without_grasp > self.max_steps_close:
            time_pressure_penalty = -5.0  # Strong penalty for staying close too long
        
        # Progressive reward for staying close to club
        proximity_bonus = 0.0
        if self.close_to_club:
            proximity_bonus = 1.0  # Stronger proximity bonus
        
        # Aggressive Stage-A reward formula
        r_extra = (
            distance_reward              # Distance attractor (enhanced)
            + 0.5 * align               # Orientation alignment (enhanced)
            + contact                   # Both-finger contact (enhanced)
            + grasped                   # Binary grasp (10x stronger)
            + lifted                    # Lifted a bit (enhanced)
            + gripper_close_bonus       # Gripper close bonus (5x stronger)
            + proximity_bonus           # Proximity bonus (enhanced)
            + no_grasp_penalty          # NEW: No grasp penalty
            + gripper_open_penalty      # NEW: Gripper open penalty
            + time_pressure_penalty     # NEW: Time pressure penalty
        )
        
        # Update consecutive grasp tracking
        if progress['is_grasped']:
            self.consecutive_grasp_steps += 1
            if not self.grasped_this_episode:
                self.grasped_this_episode = True
                self.grasp_count += 1
            # Reset close counter when grasped
            self.steps_close_without_grasp = 0
        else:
            self.consecutive_grasp_steps = 0
            self.gripper_closed_near_club = False
        
        # Check for grasp latch trigger
        if contact and not self.latched:
            self.latched = True
            self.latch_steps = 30
        
        return reward + r_extra
    
    def _scale_action(self, action: np.ndarray, ee_pos: np.ndarray, club_pos: np.ndarray) -> np.ndarray:
        """Aggressive action scaling with very aggressive gripper control"""
        
        out = action.copy()
        
        # Distance-based position scaling
        d = np.linalg.norm(ee_pos - club_pos)
        
        if d <= self.DIST_NEAR:
            pos_scale = self.POS_NEAR
            # When very close, allow even smaller movements for precision
            if d < self.GRASP_DISTANCE_THRESHOLD:
                pos_scale *= 0.3  # Very small movements when very close
        else:
            pos_scale = self.POS_FAR
        
        out[0:3] *= pos_scale
        out[3:6] *= self.ROT_SCALE
        
        # Very aggressive gripper control
        gripper_intent = action[6]
        
        # Extremely aggressive gripper control when close to club
        if self.close_to_club:
            # Very low thresholds when close to club
            if gripper_intent > 0.05:  # Very slightly positive
                self.gripper_state = 1.0  # Open
            elif gripper_intent < -0.05:  # Very slightly negative
                self.gripper_state = -1.0  # Close
        else:
            # Normal thresholds when far from club
            if gripper_intent > 0.2:
                self.gripper_state = 1.0
            elif gripper_intent < -0.2:
                self.gripper_state = -1.0
        
        # Apply latch logic
        if self.latch_steps > 0:
            self.gripper_state = -1.0  # Keep closed
            self.latch_steps -= 1
            if self.latch_steps <= 0:
                self.latched = False
        
        out[6] = self.gripper_state
        
        return out
    
    def reset(self, **kwargs):
        """Reset with aggressive grasping state"""
        
        obs, info = super().reset(**kwargs)
        
        # Reset aggressive grasping state
        self.steps_close_without_grasp = 0
        
        return obs, info
    
    def get_info(self) -> Dict:
        """Get enhanced info including aggressive metrics"""
        
        info = super().get_info()
        info.update({
            'steps_close_without_grasp': self.steps_close_without_grasp,
            'max_steps_close': self.max_steps_close,
        })
        return info
