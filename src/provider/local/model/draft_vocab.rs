//! The draft vocabulary of an in-trunk prediction head
//! ([`DraftVocab`]): which token ids a
//! draft step ranks. A draft is only a proposal (the trunk verifies every
//! one against its full LM head), so ranking fewer rows costs proposal
//! quality, never output.
//!
//! # List
//!
//! A list file holds token ids as decimal numbers separated by whitespace,
//! with `#` comment lines. It has two tiers, each in ascending id order: the
//! *base* ids up to the first id smaller than the one before it, then the
//! *added* ids. A comment holding `n_vocab=<n>` names the vocabulary the list
//! was made for, and a model with another vocabulary refuses it.
//!
//! The list shipped for Qwen 4 (`qwen4exp`, 248,320 ids:
//! `QWEN4_LIST`, 40,282 base and 65,774 added ids) is Basalt's
//! `data/draft-vocab/qwen4-mtp.txt` (<https://github.com/jesdga95/basalt>,
//! commit `f88eaab`), copied unchanged under the MIT License: see
//! `draft_vocab/LICENSE-basalt`. Its header describes how the ids were
//! chosen (token frequency in model output, text and source code).
//!
//! # Rows a step ranks
//!
//! A draft step ranks the base rows, plus up to [`CONTEXT_ROWS`] *context
//! rows*: tokens the conversation used that neither tier holds (a name, a
//! rare word), noted as the head observes them ([`DraftRows::note`]), the
//! oldest replaced first once all are taken. For [`ADDED_ROUNDS`] draft
//! rounds after the trunk committed a token only the added tier holds, the
//! added rows are ranked too. These are Basalt's rules (its context rows
//! and tiers); the counts are its defaults.

use crate::error::CucaError;
use crate::provider::local::DraftVocab;

/// The draft vocabulary list shipped for Qwen 4; see the [module docs](self).
#[cfg(feature = "provider-local-qwen4")]
pub(crate) const QWEN4_LIST: &str = include_str!("draft_vocab/qwen4-mtp.txt");

/// Token ids a draft step ranks by default ([`DraftVocab::Prefix`]): the
/// first ones of the vocabulary.
pub(crate) const PREFIX_ROWS: usize = 65_536;

/// Context rows a draft step ranks besides the list.
pub(crate) const CONTEXT_ROWS: usize = 512;

/// Draft rounds the added tier stays ranked after a token only it holds.
pub(crate) const ADDED_ROUNDS: usize = 32;

/// The ids of a draft vocabulary list, by tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DraftList {
    pub(crate) base: Vec<u32>,
    pub(crate) added: Vec<u32>,
}

impl DraftList {
    /// The list `vocab` selects for a model of `n_vocab` token ids: `None`
    /// for the head's own default ([`DraftVocab::Prefix`]) and for the whole
    /// vocabulary ([`DraftVocab::Full`]), which need no list.
    ///
    /// # Errors
    ///
    /// [`CucaError::Io`] for a list file that cannot be read;
    /// [`CucaError::Config`] for a list that does not parse, names another
    /// vocabulary or holds an id outside this one.
    pub(crate) fn resolve(vocab: &DraftVocab, n_vocab: usize) -> Result<Option<Self>, CucaError> {
        match vocab {
            DraftVocab::Prefix | DraftVocab::Full => Ok(None),
            #[cfg(feature = "provider-local-qwen4")]
            DraftVocab::Qwen4 => {
                Self::parse(QWEN4_LIST, n_vocab, "the Qwen 4 draft vocabulary").map(Some)
            }
            #[cfg(not(feature = "provider-local-qwen4"))]
            DraftVocab::Qwen4 => Err(crate::provider::local::feature_off(
                "`draft_vocab \"qwen4\"`",
                "provider-local-qwen4",
            )),
            DraftVocab::File(path) => {
                let text = std::fs::read_to_string(path).map_err(|e| CucaError::Io {
                    message: format!("draft vocabulary `{}`: {e}", path.display()),
                })?;
                Self::parse(
                    &text,
                    n_vocab,
                    &format!("draft vocabulary `{}`", path.display()),
                )
                .map(Some)
            }
        }
    }

    /// Parse `text` (see the [module docs](self)) for a model of `n_vocab`
    /// ids; `what` names the list in errors.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] as [`DraftList::resolve`].
    pub(crate) fn parse(text: &str, n_vocab: usize, what: &str) -> Result<Self, CucaError> {
        let mut ids = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if let Some(comment) = line.strip_prefix('#') {
                if let Some(n) = comment
                    .split_whitespace()
                    .find_map(|w| w.strip_prefix("(n_vocab=").or(w.strip_prefix("n_vocab=")))
                {
                    let n: usize = n
                        .trim_end_matches(|c: char| !c.is_ascii_digit())
                        .parse()
                        .map_err(|_| {
                            CucaError::Config(format!("{what}: a bad `n_vocab` in {line:?}"))
                        })?;
                    if n != n_vocab {
                        return Err(CucaError::Config(format!(
                            "{what} is for a vocabulary of {n} token ids, the model has {n_vocab}"
                        )));
                    }
                }
                continue;
            }
            for word in line.split_whitespace() {
                let id: u32 = word.parse().map_err(|_| {
                    CucaError::Config(format!("{what}: {word:?} is not a token id"))
                })?;
                if id as usize >= n_vocab {
                    return Err(CucaError::Config(format!(
                        "{what}: token id {id} lies outside the vocabulary of {n_vocab}"
                    )));
                }
                ids.push(id);
            }
        }
        if ids.is_empty() {
            return Err(CucaError::Config(format!("{what} holds no token id")));
        }
        let split = ids
            .windows(2)
            .position(|w| w[1] < w[0])
            .map_or(ids.len(), |i| i + 1);
        let added = ids.split_off(split);
        if added.windows(2).any(|w| w[1] <= w[0]) || ids.windows(2).any(|w| w[1] == w[0]) {
            return Err(CucaError::Config(format!(
                "{what}: each tier must list ascending ids, without repeats"
            )));
        }
        Ok(Self { base: ids, added })
    }
}

/// Where a token id stands in a [`DraftRows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Member {
    Outside,
    Base,
    Added,
    /// In context row `n`.
    Context(u16),
}

/// The rows one sequence's draft steps rank over a [`DraftList`]: the
/// tiers, the context rows and the added tier's recency (host bookkeeping;
/// the device rows follow [`DraftRows::note`]).
#[derive(Debug, Clone)]
pub(crate) struct DraftRows {
    member: Vec<Member>,
    /// The token id of every taken context row.
    context: Vec<u32>,
    /// The context row the next new token replaces once every row is taken.
    next: usize,
    /// Draft rounds left that rank the added tier.
    added_rounds: usize,
}

impl DraftRows {
    /// No context rows yet, over the `n_vocab` ids of `list`.
    pub(crate) fn new(list: &DraftList, n_vocab: usize) -> Self {
        let mut member = vec![Member::Outside; n_vocab];
        for &id in &list.added {
            member[id as usize] = Member::Added;
        }
        for &id in &list.base {
            member[id as usize] = Member::Base;
        }
        Self {
            member,
            context: Vec::with_capacity(CONTEXT_ROWS),
            next: 0,
            added_rounds: 0,
        }
    }

    /// Forget the context rows and the added tier's recency (a new
    /// conversation).
    pub(crate) fn reset(&mut self) {
        for &id in &self.context {
            self.member[id as usize] = Member::Outside;
        }
        self.context.clear();
        self.next = 0;
        self.added_rounds = 0;
    }

    /// The trunk committed `tokens`: every one outside both tiers and the
    /// context rows takes a context row (the oldest once all are taken), and
    /// one only the added tier holds keeps that tier ranked for
    /// [`ADDED_ROUNDS`] rounds. Returns the context rows written, `(row,
    /// id)`, for the device copy.
    pub(crate) fn note(&mut self, tokens: &[u32]) -> Vec<(usize, u32)> {
        let mut writes = Vec::new();
        for &id in tokens {
            let Some(&m) = self.member.get(id as usize) else {
                continue;
            };
            match m {
                Member::Added => self.added_rounds = ADDED_ROUNDS,
                Member::Outside => {
                    let row = if self.context.len() < CONTEXT_ROWS {
                        self.context.push(id);
                        self.context.len() - 1
                    } else {
                        let row = self.next;
                        self.member[self.context[row] as usize] = Member::Outside;
                        self.context[row] = id;
                        self.next = (row + 1) % CONTEXT_ROWS;
                        row
                    };
                    // Rows are below CONTEXT_ROWS, which fits a u16.
                    self.member[id as usize] = Member::Context(row as u16);
                    writes.push((row, id));
                }
                Member::Base | Member::Context(_) => {}
            }
        }
        writes
    }

    /// Whether this round ranks the added tier; counts the round.
    pub(crate) fn take_round(&mut self) -> bool {
        let on = self.added_rounds > 0;
        self.added_rounds = self.added_rounds.saturating_sub(1);
        on
    }

    /// The token id of every taken context row, in row order.
    pub(crate) fn context(&self) -> &[u32] {
        &self.context
    }

    /// Whether a round (`added`: one that ranks the added tier) ranks `id`:
    /// a base id, a context row, or an added id in such a round.
    pub(crate) fn ranks(&self, id: usize, added: bool) -> bool {
        match self.member.get(id) {
            Some(Member::Base | Member::Context(_)) => true,
            Some(Member::Added) => added,
            Some(Member::Outside) | None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "provider-local-qwen4")]
    fn the_shipped_list_parses_into_its_two_tiers() {
        let list = DraftList::parse(QWEN4_LIST, 248_320, "qwen4").unwrap();
        assert_eq!((list.base.len(), list.added.len()), (40_282, 65_774));
        assert!(DraftList::parse(QWEN4_LIST, 151_936, "qwen4").is_err());
    }

    #[test]
    #[cfg(not(feature = "provider-local-qwen4"))]
    fn the_qwen4_list_is_refused_naming_its_feature() {
        let err = DraftList::resolve(&DraftVocab::Qwen4, 248_320).unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains("provider-local-qwen4")),
            "{err}"
        );
    }

    #[test]
    fn a_list_rejects_ids_outside_the_vocabulary_and_unordered_tiers() {
        assert!(DraftList::parse("# n_vocab=10\n1 2 3", 10, "t").is_ok());
        assert!(DraftList::parse("1 2 30", 10, "t").is_err());
        assert!(DraftList::parse("1 1 2", 10, "t").is_err());
        assert!(DraftList::parse("5 6 1 3 2", 10, "t").is_err());
        assert!(DraftList::parse("# nothing", 10, "t").is_err());
    }

    /// Context rows take the tokens neither tier holds, once each, then
    /// replace the oldest; an added-tier token turns that tier on for a
    /// while; a reset forgets both.
    #[test]
    fn context_rows_follow_the_conversation() {
        let list = DraftList::parse("1 2 3 0 9", 1000, "t").unwrap();
        assert_eq!(
            (list.base.clone(), list.added.clone()),
            (vec![1, 2, 3], vec![0, 9])
        );
        let mut rows = DraftRows::new(&list, 1000);
        assert_eq!(rows.note(&[1, 5, 5, 2, 7]), vec![(0, 5), (1, 7)]);
        assert!(!rows.take_round());
        rows.note(&[9]);
        assert!((0..ADDED_ROUNDS).all(|_| rows.take_round()));
        assert!(!rows.take_round());
        let many: Vec<u32> = (100..100 + CONTEXT_ROWS as u32 + 2).collect();
        let writes = rows.note(&many);
        assert_eq!(writes.len(), many.len());
        // Rows 2.. were free; the last four replace rows 0 to 3, the oldest.
        let tail = [(2, many[many.len() - 2]), (3, many[many.len() - 1])];
        assert_eq!(writes[writes.len() - 2..], tail);
        assert_eq!(rows.context().len(), CONTEXT_ROWS);
        assert_eq!(
            rows.note(&[5]),
            vec![(4, 5)],
            "5 was replaced, so it comes back"
        );
        rows.reset();
        assert!(rows.context().is_empty());
        assert_eq!(rows.note(&[7]), vec![(0, 7)]);
    }
}
