-- 台灣手語反查字典：資料庫結構（MySQL 8）
-- 字典的向量也存在資料庫裡：新增詞彙只要寫入一筆示範影片與它的向量，不必重新訓練模型。

SET NAMES utf8mb4;

CREATE TABLE users (
  id            INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  username      VARCHAR(32)  NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  display_name  VARCHAR(32)  NOT NULL,
  role          ENUM('admin','user') NOT NULL DEFAULT 'user',
  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_login_at DATETIME NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 詞彙。level 與 test_* 來自離線評估（輪流考）；管理員新增的詞沒有評估資料。
CREATE TABLE words (
  id          INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  text        VARCHAR(32) COLLATE utf8mb4_bin NOT NULL UNIQUE,   -- 大小寫視為不同的詞（LINE、line）
  level       ENUM('best','good','likely','hard','few','new') NOT NULL DEFAULT 'new',
  test_count  INT UNSIGNED NOT NULL DEFAULT 0,
  test_top1   INT UNSIGNED NOT NULL DEFAULT 0,
  test_top10  INT UNSIGNED NOT NULL DEFAULT 0,
  source      ENUM('ccu','custom') NOT NULL DEFAULT 'ccu',
  created_by  INT UNSIGNED NULL,
  created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_words_creator FOREIGN KEY (created_by) REFERENCES users(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 示範影片：一個詞可以有多種打法，每種打法一支影片、一個 768 維向量。
-- ccu_path 有值時直接播放中正辭典官網的影片；local_file 是本機備份或管理員上傳的影片。
CREATE TABLE sign_videos (
  id          INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  word_id     INT UNSIGNED NOT NULL,
  video_key   VARCHAR(16) NOT NULL,
  label       VARCHAR(64) NOT NULL,
  ccu_path    VARCHAR(255) NULL,
  local_file  VARCHAR(255) NULL,
  embedding   BLOB NOT NULL,
  created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_word_video (word_id, video_key),   -- 手勢相同的詞共用同一支影片，所以同一支可以屬於好幾個詞
  INDEX idx_video_key (video_key),
  CONSTRAINT fk_videos_word FOREIGN KEY (word_id) REFERENCES words(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 每次辨識的結果（不存畫面或骨架，只存結果，用來統計系統使用情況）。
CREATE TABLE recognitions (
  id          BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  user_id     INT UNSIGNED NULL,
  mode        ENUM('auto','manual','clip') NOT NULL,
  top1_word_id INT UNSIGNED NULL,
  top1_prob   FLOAT NOT NULL,
  frames      SMALLINT UNSIGNED NOT NULL,
  latency_ms  INT UNSIGNED NOT NULL,
  created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_rec_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  CONSTRAINT fk_rec_word FOREIGN KEY (top1_word_id) REFERENCES words(id) ON DELETE SET NULL,
  INDEX idx_rec_time (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 練習紀錄：登入後選一個目標詞來比，記下目標詞排在第幾名（不在前 10 名時為 NULL）。
CREATE TABLE practice_records (
  id             BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  user_id        INT UNSIGNED NOT NULL,
  word_id        INT UNSIGNED NOT NULL,
  recognition_id BIGINT UNSIGNED NULL,
  rank_in_top10  TINYINT UNSIGNED NULL,
  created_at     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_prac_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
  CONSTRAINT fk_prac_word FOREIGN KEY (word_id) REFERENCES words(id) ON DELETE CASCADE,
  CONSTRAINT fk_prac_rec  FOREIGN KEY (recognition_id) REFERENCES recognitions(id) ON DELETE SET NULL,
  INDEX idx_prac_user (user_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
