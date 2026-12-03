-- Substitute an integer match ID from the frozen manifest and page OFFSET.
-- Check every connector response for truncation and verify the final row count.
SELECT match_id, event_id, period, minute, second, match_timestamp, team_id, opponent_team_id, player_id, type_primary, type_secondary, loc_x, loc_y, possession_id, possession_event_index, related_event_id, pass_accurate, pass_end_location_x, pass_end_location_y, carry_end_location_x, carry_end_location_y, shot_is_goal, shot_on_target, shot_body_part, shot_goal_zone, ground_duel_duel_type, ground_duel_related_duel_id, ground_duel_kept_possession, ground_duel_recovered_possession, ground_duel_take_on, aerial_duel_related_duel_id, aerial_duel_first_touch
FROM wyscout_dev.wyscout.events
WHERE match_id = 5726587
ORDER BY event_id
LIMIT 100 OFFSET 0;
