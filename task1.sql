DROP TABLE IF EXISTS  user_sessions;
CREATE TABLE user_sessions (
		user_id		Integer NOT NULL, 
		first_ts	Integer NOT NULL, 
		last_ts		Integer NOT NULL, 
		pages		Integer, 
		browser		Integer, 
		source_		Integer
)
;

-- Згенеровані дані для тесту
INSERT INTO user_sessions (user_id, first_ts, last_ts, pages, browser, source_) VALUES
-- ====== КОРИСТУВАЧ 1 (Source 3) ======
-- Реєстрація: 2026-05-10. Повернення: 2026-05-11 (Дає + для Retention)
-- Останній візит: 11 травня (Відсутній 9 днів -> Потрапить у звіт 3)
-- Сторінки: 10 і 5 (Разом 15 — це набагато вище середнього для Source 3)
(1, 1778379600, 1778383200, 10, 1, 3), -- 2026-05-10 
(1, 1778466000, 1778469600, 5,  1, 3), -- 2026-05-11 (Останній день)

-- ====== КОРИСТУВАЧ 2 (Source 3) ======
-- Реєстрація: 2026-05-12. На наступний день НЕ повернувся (0 для Retention)
-- Останній візит: 12 травня (Відсутній 8 днів -> Потрапить у звіт 3)
-- Сторінки: 1 (Нижче середнього для Source 3)
(2, 1778552400, 1778553000, 1,  1, 3), -- 2026-05-12 (Останній день)

-- ====== КОРИСТУВАЧ 3 (Source 1) ======
-- Реєстрація: 2026-05-19. Повернення: 2026-05-20 (Дає + для Retention)
-- Останній візит: Сьогодні, 20 травня (Активний -> НЕ потрапить у звіт 3)
-- Сторінки: 4
(3, 1779157200, 1779160800, 2,  2, 1), -- 2026-05-19
(3, 1779243600, 1779247200, 2,  2, 1), -- 2026-05-20 (Останній день)

-- ====== КОРИСТУВАЧ 4 (Source 1) ======
-- Реєстрація: 2026-05-19. Сьогодні не зайшов (0 для Retention)
-- Останній візит: 19 травня (Відсутній 1 день -> НЕ потрапить у звіт 3)
-- Сторінки: 6 (Вище середнього для Source 1)
(4, 1779171600, 1779175200, 6,  2, 1), -- 2026-05-19 (Останній день)

-- ====== КОРИСТУВАЧ 5 (Source 2) ======
-- Реєстрація: 2026-05-16. Повернення: 2026-05-17 (Дає + для Retention)
-- Останній візит: 17 травня. Має ДВІ сесії в цей день (Мають сумуватися: 3 + 4 = 7 сторінок)
-- Відсутній: Рівно 3 дні (Граничний кейс -> Потрапить у звіт 3 завдяки '>= 3')
(5, 1778898000, 1778901600, 2,  1, 2), -- 2026-05-16
(5, 1778984400, 1778988000, 3,  1, 2), -- 2026-05-17 (Сесія 1)
(5, 1778998800, 1779002400, 4,  1, 2), -- 2026-05-17 (Сесія 2)

-- ====== КОРИСТУВАЧ 6 (Source 2) ======
-- Реєстрація: Сьогодні, 2026-05-20. Ретеншен для цієї когорти порахується завтра.
-- Останній візит: 20 травня (Активний -> НЕ потрапить у звіт 3)
-- Сторінки: 3
(6, 1779258000, 1779261600, 3,  3, 2); -- 2026-05-20 (Останній день)
;


-- 1. Ретеншен LT1 по днях (який відсоток від користувачів залогінилося на 
-- наступний день після реєстрації)
SELECT a.reg_day, a.users AS all_users,
	   COALESCE(r.r_users, 0) AS returned_users,
	   ROUND((COALESCE(r.r_users, 0)::NUMERIC / a.users) * 100, 3) AS lt1_interest   
FROM (
		SELECT reg_day, COUNT(DISTINCT user_id) AS r_users  
		FROM (
				SELECT user_id, DATE(TO_TIMESTAMP(first_ts)) AS first_ts_date, 
						MIN(DATE(TO_TIMESTAMP(first_ts))) OVER (PARTITION BY user_id)
						AS reg_day,
						(MIN(DATE(TO_TIMESTAMP(first_ts))) OVER (PARTITION BY user_id) + INTERVAL '1 DAY')::DATE
						AS next_day
				FROM user_sessions			
			 )
		WHERE first_ts_date = next_day
		GROUP BY reg_day
	 ) AS r -- returned users
RIGHT JOIN (
		SELECT reg_day, COUNT(DISTINCT(user_id)) AS users  
		FROM (
				SELECT user_id,
						MIN(DATE(TO_TIMESTAMP(first_ts))) OVER (PARTITION BY user_id)
						AS reg_day
				FROM user_sessions
			 )
		GROUP BY reg_day
	 ) AS a -- all users
	 ON r.reg_day = a.reg_day
ORDER BY reg_day
;

-- 2. Вивести різницю кількості переглянутих сторінок кожного користувача 
-- і середнього значення по source.
SELECT user_id, source_, pages,  ROUND(avg_pages_s, 2) AS avg_pages_s,
	   ROUND(pages - avg_pages_s, 2) AS page_diff
FROM (
		SELECT user_id, source_, pages,  
		AVG(pages) OVER (PARTITION BY source_) AS avg_pages_s
		FROM user_sessions
	 ) AS avg_pages
ORDER BY source_
;

-- 3. Вивести структуру кількості переглянутих сторінок в останній день логіну для
-- користувачів, котрі не заходили 3 і більше днів на цей момент.

SELECT user_id, last_ts_date, sum_pages
FROM (
		SELECT user_id, DATE(TO_TIMESTAMP(last_ts)) AS last_ts_date, 
						SUM(pages) AS sum_pages,
						ROW_NUMBER() OVER (
											PARTITION BY user_id
											ORDER BY DATE(TO_TIMESTAMP(last_ts)) DESC
										  ) AS rn -- останній день логіну
		FROM user_sessions
		GROUP BY user_id, DATE(TO_TIMESTAMP(last_ts))
	 ) AS filtered
WHERE rn = 1
	  AND (CURRENT_DATE - last_ts_date) >= 3
ORDER BY user_id
;
