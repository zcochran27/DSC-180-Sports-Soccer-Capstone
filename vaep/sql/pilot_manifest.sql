WITH scope AS (
SELECT m.match_id,m.comp_id,m.season_id,m.date_utc,m.status,m.duration,m.home_team_id,m.away_team_id,m.home_score,m.away_score,c.name competition_name
FROM wyscout_dev.wyscout.matches m
JOIN wyscout_dev.wyscout.season_terms st USING(season_id,comp_id)
JOIN wyscout_dev.wyscout.competitions c USING(comp_id)
WHERE st.year=2025 AND st.term='Fall' AND st.kind='regular' AND c.gender='male' AND c.division_level=1 AND m.status='Played' AND m.duration='Regular'
AND m.date_utc >= '2025-08-01' AND m.date_utc < '2025-12-01'),
counts AS (SELECT e.match_id,count(*) expected_rows,count_if(e.period='1H') first_half,count_if(e.period='2H') second_half FROM wyscout_dev.wyscout.events e JOIN scope s USING(match_id) GROUP BY e.match_id)
SELECT s.*,n.expected_rows FROM scope s JOIN counts n USING(match_id)
WHERE n.first_half>0 AND n.second_half>0 AND n.expected_rows>=800
QUALIFY row_number() OVER(PARTITION BY date_trunc('week',date_utc) ORDER BY hash(s.match_id,180))<=3
ORDER BY date_utc,match_id
