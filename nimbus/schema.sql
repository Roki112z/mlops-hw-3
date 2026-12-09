CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
 corpus text, doc text, version int, part int, body text NOT NULL, title text, scope text, tenant text,
 kind text, active boolean NOT NULL, start_at int, embedding vector(384),
 PRIMARY KEY(corpus,doc,version,part));
CREATE TABLE IF NOT EXISTS indexes(corpus text PRIMARY KEY, revision text NOT NULL);
CREATE TABLE IF NOT EXISTS accounts (space text, tenant text, body jsonb, PRIMARY KEY(space,tenant));
CREATE TABLE IF NOT EXISTS statuses (space text, service text, region text, body jsonb, PRIMARY KEY(space,service,region));
CREATE TABLE IF NOT EXISTS tickets (space text, id text, owner text, tenant text, idem text, payload_hash text, body jsonb,
 PRIMARY KEY(space,id), UNIQUE(space,owner,idem));
CREATE TABLE IF NOT EXISTS dialogs (space text, id text, owner text, PRIMARY KEY(space,id));
CREATE TABLE IF NOT EXISTS runs (space text, id text, dialog text, owner text, idem text, input text,
 config text, state text, answer text, trace jsonb, started timestamptz DEFAULT now(),
 PRIMARY KEY(space,id), UNIQUE(space,owner,dialog,idem));
CREATE TABLE IF NOT EXISTS messages (space text, run text, dialog text, owner text, question text, answer text,
 memory_epoch int, created timestamptz DEFAULT now(), PRIMARY KEY(space,run));
CREATE TABLE IF NOT EXISTS memories (space text, owner text, name text, version int, deleted boolean, value text,
 PRIMARY KEY(space,owner,name));
CREATE TABLE IF NOT EXISTS memory_vectors (space text, owner text, name text, version int, embedding vector(384),
 PRIMARY KEY(space,owner,name,version));
CREATE TABLE IF NOT EXISTS proposals (space text, id text, dialog text, owner text, body jsonb, state text,
 ticket text, PRIMARY KEY(space,id));
CREATE TABLE IF NOT EXISTS confirmations (space text, owner text, idem text, proposal text,
 PRIMARY KEY(space,owner,idem));
