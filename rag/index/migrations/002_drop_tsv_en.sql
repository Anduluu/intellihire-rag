-- 2026-10-08: the lexical column uses the 'simple' configuration, chosen on evaluation evidence
-- (rag/data/reports/FROZEN.md). The experimental English column is dropped.
DROP INDEX IF EXISTS chunks_tsv_en_gin;
ALTER TABLE chunks DROP COLUMN IF EXISTS tsv_en;
