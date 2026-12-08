//! Streaming generation: stop sequences, multi-EOS, incremental detokenization.
//!
//! This is the coordination layer W1 asks for. It owns no model and no tensor
//! operations; it takes already-selected token IDs and decides when a sequence
//! stops and what text is safe to emit right now.
//!
//! # Why the byte layer is explicit
//!
//! [`crate::decoder::IncrementalDecoder`] works in token space and a tokenizer
//! decodes tokens to bytes. A single token can legitimately end mid-codepoint
//! (a 4-byte emoji split across two tokens is normal, not an error), and
//! [`rci_tokenizer::Tokenizer::decode`] rejects non-UTF-8 outright. So emitted
//! text must be buffered until a codepoint boundary is available. Doing that
//! here, once, is why callers no longer need "an application's incremental UTF-8
//! handling".

/// Stop conditions for a streaming sequence.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StopCriteria {
    /// Generation stops when any of these tokens is selected. Several IDs are
    /// allowed because real checkpoints have multiple end-of-sequence tokens
    /// (for example a base EOS plus per-format terminators).
    pub eos_tokens: Vec<u32>,
    /// Generation stops when the decoded tail matches any of these strings.
    ///
    /// Matching is on *decoded text*, so a stop sequence may span several
    /// tokens or end mid-token. Entries must be non-empty.
    pub stop_sequences: Vec<String>,
    /// When true, text up to and including the stop sequence is emitted. When
    /// false (the default) the matched stop text is withheld, which is what a
    /// chat caller almost always wants. This mirrors the existing 2.0.0 rule
    /// that a stop token's inclusion in output is explicit rather than implied.
    pub emit_stop_text: bool,
}

/// Why a sequence stopped, or why a step could not proceed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamStop {
    /// A token from [`StopCriteria::eos_tokens`] was selected.
    Eos(u32),
    /// Decoded text matched this stop sequence (index into the criteria list).
    StopSequence(usize),
    /// The caller's token budget was reached.
    TokenLimit,
    /// No further tokens are available from the model.
    Exhausted,
}

/// An error from streaming selection or detokenization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamError {
    /// A token ID lies outside the vocabulary.
    UnknownToken(u32),
    /// A stop sequence was empty, which would match immediately and forever.
    EmptyStopSequence,
    /// Decoded bytes were not valid UTF-8 at a point where a boundary was
    /// expected. This indicates a broken tokenizer, not merely a split
    /// codepoint, because split codepoints are buffered rather than rejected.
    InvalidUtf8,
    /// A length or counter overflowed.
    Overflow,
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownToken(id) => write!(f, "token {id} is outside the vocabulary"),
            Self::EmptyStopSequence => write!(f, "stop sequences must be nonempty"),
            Self::InvalidUtf8 => write!(f, "decoded bytes are not valid UTF-8"),
            Self::Overflow => write!(f, "stream counter overflow"),
        }
    }
}

impl std::error::Error for StreamError {}

/// How many bytes of a UTF-8 sequence are present given its lead byte.
///
/// Returns `0` for a continuation byte or an invalid lead, which callers treat
/// as "cannot be the start of a codepoint".
fn utf8_sequence_len(lead: u8) -> usize {
    match lead {
        0x00..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 0,
    }
}

/// Number of bytes at the end of `bytes` that form an incomplete codepoint.
fn incomplete_tail_len(bytes: &[u8]) -> usize {
    // A codepoint is at most 4 bytes, so only the last 3 can start one that
    // reaches past the end.
    let limit = bytes.len().min(3);
    for back in 1..=limit {
        let start = bytes.len() - back;
        let lead = bytes[start];
        let needed = utf8_sequence_len(lead);
        if needed == 0 {
            // Continuation byte: keep scanning back for its lead.
            continue;
        }
        return if needed > back { back } else { 0 };
    }
    // All of the last three bytes are continuation bytes with no lead in reach,
    // which is malformed rather than merely truncated.
    0
}

/// Accumulates token bytes and yields only text that is safe to display.
///
/// Text is emitted on codepoint boundaries, so a split multi-byte character is
/// never emitted as replacement characters or split across callbacks.
#[derive(Debug, Clone, Default)]
pub struct IncrementalDetokenizer {
    pending: Vec<u8>,
    emitted: String,
}

impl IncrementalDetokenizer {
    /// A fresh detokenizer with no buffered bytes.
    pub fn new() -> Self {
        Self::default()
    }

    /// Push raw token bytes, returning the newly available UTF-8 text.
    ///
    /// Returns an empty string when the bytes only extend a codepoint that is
    /// still incomplete. The returned text is always a suffix of the eventual
    /// full decode, never a lossy stand-in.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<&str, StreamError> {
        let start = self.emitted.len();
        self.pending.extend_from_slice(bytes);
        let hold = incomplete_tail_len(&self.pending);
        let ready = self.pending.len() - hold;
        if ready == 0 {
            return Ok(&self.emitted[start..]);
        }
        let chunk =
            std::str::from_utf8(&self.pending[..ready]).map_err(|_| StreamError::InvalidUtf8)?;
        self.emitted.push_str(chunk);
        self.pending.drain(..ready);
        Ok(&self.emitted[start..])
    }

    /// Flush the buffer, erroring if it ends mid-codepoint.
    ///
    /// Call this at end of stream. A trailing incomplete codepoint is a real
    /// defect, so it is reported rather than silently dropped.
    pub fn finish(&mut self) -> Result<&str, StreamError> {
        let start = self.emitted.len();
        if self.pending.is_empty() {
            return Ok(&self.emitted[start..]);
        }
        let chunk = std::str::from_utf8(&self.pending).map_err(|_| StreamError::InvalidUtf8)?;
        self.emitted.push_str(chunk);
        self.pending.clear();
        Ok(&self.emitted[start..])
    }

    /// All text emitted so far. Retained only for reporting, never for selection.
    pub fn text(&self) -> &str {
        &self.emitted
    }

    /// Bytes held back awaiting a codepoint boundary.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Take the buffered text, leaving the buffer empty.
    pub fn take(&mut self) -> String {
        std::mem::take(&mut self.emitted)
    }
}

/// Longest stop sequence in bytes, the lookahead needed before text is safe.
fn stop_window(sequences: &[String]) -> usize {
    sequences.iter().map(|s| s.len()).max().unwrap_or(0)
}

/// A token-by-token streaming driver.
///
/// The caller supplies a closure that yields the next token ID (usually wrapping
/// A token-by-token streaming driver.
///
/// The caller feeds selected token IDs and receives only text that is safe to
/// display: never a partial codepoint, and never a prefix that could still
/// become a stop sequence. The driver holds at most one stop-window of lookahead
/// in addition to the text it has already emitted, so it does not accumulate the
/// token sequence.
///
/// # Stop-text semantics
///
/// Because a stop sequence can only be recognised after its final byte arrives,
/// text is emitted with `longest_stop_sequence - 1` bytes of lookahead retained.
/// That is what makes withholding exact: when a match fires, the unseen tail is
/// simply dropped instead of being retracted from a caller that already saw it.
pub struct TokenStream<'a> {
    tokenizer: &'a dyn rci_tokenizer::Tokenizer,
    criteria: StopCriteria,
    budget: usize,
    produced: usize,
    /// Raw token bytes not yet committed to `pending_text`.
    byte_buffer: Vec<u8>,
    /// Decoded text not yet emitted, up to the lookahead window.
    pending_text: String,
    /// Text published by the current `step`, replaced on every call.
    ///
    /// Deliberately not accumulated: a streaming caller that concatenated every
    /// chunk would defeat the point of streaming, and W1 requires the driver to
    /// work without retaining the full sequence.
    chunk: String,
    /// Bytes handed to the caller so far, for reporting only.
    emitted_bytes: usize,
    stopped: Option<StreamStop>,
    emit_stop_text: bool,
    window: usize,
}

impl<'a> TokenStream<'a> {
    /// Build a stream over `tokenizer` with `criteria` and a token budget.
    pub fn new(
        tokenizer: &'a dyn rci_tokenizer::Tokenizer,
        criteria: StopCriteria,
        budget: usize,
    ) -> Result<Self, StreamError> {
        if criteria.stop_sequences.iter().any(|s| s.is_empty()) {
            return Err(StreamError::EmptyStopSequence);
        }
        let window = stop_window(&criteria.stop_sequences);
        let emit_stop_text = criteria.emit_stop_text;
        Ok(Self {
            tokenizer,
            criteria,
            budget,
            produced: 0,
            byte_buffer: Vec::new(),
            pending_text: String::new(),
            chunk: String::new(),
            emitted_bytes: 0,
            stopped: None,
            emit_stop_text,
            window,
        })
    }

    /// Feed one selected token, returning text that is now safe to display.
    ///
    /// An empty return is normal and does not mean the stream finished; check
    /// [`Self::stopped`].
    pub fn step(&mut self, token: u32) -> Result<&str, StreamError> {
        if self.stopped.is_some() {
            return Ok("");
        }
        // EOS is checked before decoding: an EOS token is a control signal, not
        // text, and must never appear in output.
        if self.criteria.eos_tokens.contains(&token) {
            self.stopped = Some(StreamStop::Eos(token));
            return Ok("");
        }
        if self.produced >= self.budget {
            self.stopped = Some(StreamStop::TokenLimit);
            return Ok("");
        }

        self.byte_buffer
            .extend_from_slice(&self.decode_token(token)?);
        self.produced = self.produced.checked_add(1).ok_or(StreamError::Overflow)?;

        // Promote only complete codepoints from the byte buffer.
        let hold = incomplete_tail_len(&self.byte_buffer);
        let ready = self.byte_buffer.len() - hold;
        if ready > 0 {
            let chunk = std::str::from_utf8(&self.byte_buffer[..ready])
                .map_err(|_| StreamError::InvalidUtf8)?;
            self.pending_text.push_str(chunk);
            self.byte_buffer.drain(..ready);
        }

        if let Some(index) = self.match_stop() {
            self.stopped = Some(StreamStop::StopSequence(index));
            let mask = self.visibility_mask(index);
            self.chunk.clear();
            // The stream is over, so no lookahead is needed to detect anything
            // further: flush everything the mask permits.
            self.publish(mask, true);
            return Ok(&self.chunk);
        }

        // No match: everything except the lookahead tail may be emitted.
        self.chunk.clear();
        self.publish(usize::MAX, false);
        Ok(&self.chunk)
    }

    /// Flush at end of stream, reporting a truncated codepoint as an error.
    pub fn finish(&mut self) -> Result<&str, StreamError> {
        if self.stopped.is_none() {
            self.stopped = Some(StreamStop::Exhausted);
        }
        self.chunk.clear();
        if !self.byte_buffer.is_empty() {
            // A trailing partial codepoint at end of stream is a defect.
            return Err(StreamError::InvalidUtf8);
        }
        self.publish(usize::MAX, true);
        Ok(&self.chunk)
    }

    /// Why the stream stopped, if it has.
    pub fn stopped(&self) -> Option<&StreamStop> {
        self.stopped.as_ref()
    }

    /// Non-EOS tokens consumed, whether or not their text was emitted.
    pub fn produced(&self) -> usize {
        self.produced
    }

    /// Bytes of text handed to the caller so far.
    ///
    /// A count rather than the text, because the driver does not retain it.
    pub fn emitted_bytes(&self) -> usize {
        self.emitted_bytes
    }

    /// Bytes held back awaiting a codepoint boundary.
    pub fn pending_bytes(&self) -> usize {
        self.byte_buffer.len()
    }

    /// Bytes of decoded text held back as stop-sequence lookahead.
    pub fn lookahead_bytes(&self) -> usize {
        self.pending_text.len()
    }

    /// Find a stop sequence in `pending_text` and, for the earliest one, the
    /// number of bytes that precede and overlap it.
    fn match_stop(&self) -> Option<usize> {
        let mut earliest: Option<(usize, usize)> = None;
        for (index, sequence) in self.criteria.stop_sequences.iter().enumerate() {
            if let Some(position) = self.pending_text.find(sequence) {
                earliest = match earliest {
                    Some((best, _)) if best <= position => earliest,
                    _ => Some((position, index)),
                };
            }
        }
        earliest.map(|(_, index)| index)
    }

    /// How many leading bytes of `pending_text` may be published given a match
    /// at sequence `index`.
    fn visibility_mask(&self, index: usize) -> usize {
        let sequence = &self.criteria.stop_sequences[index];
        let position = self.pending_text.find(sequence).unwrap_or(0);
        if self.emit_stop_text {
            position + sequence.len()
        } else {
            position
        }
    }

    /// Move text from `pending_text` to `emitted`, keeping a lookahead tail.
    ///
    /// `mask` caps how much may be published (`usize::MAX` for no cap). The cut
    /// always lands on a char boundary because `pending_text` holds only whole
    /// codepoints.
    fn publish(&mut self, mask: usize, final_flush: bool) {
        let keep = if final_flush || self.window == 0 {
            0
        } else {
            self.window - 1
        };
        let emittable = self.pending_text.len().saturating_sub(keep);
        let mut cut = emittable.min(mask).min(self.pending_text.len());
        while cut > 0 && !self.pending_text.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut > 0 {
            self.chunk.push_str(&self.pending_text[..cut]);
            self.emitted_bytes = self.emitted_bytes.saturating_add(cut);
            self.pending_text.drain(..cut);
        }
    }

    fn decode_token(&self, token: u32) -> Result<Vec<u8>, StreamError> {
        // Decode one token's bytes. A token that is part of a multi-byte
        // codepoint decodes to no standalone text, so its raw bytes are taken
        // from the tokenizer's byte vocabulary when available.
        let ids = [rci_tokenizer::TokenId(token)];
        let options = rci_tokenizer::DecodeOptions {
            skip_special_tokens: true,
            ..rci_tokenizer::DecodeOptions::default()
        };
        match self.tokenizer.decode(&ids, options) {
            Ok(text) => Ok(text.into_bytes()),
            // A lone continuation byte is not valid UTF-8 on its own. For a
            // byte-oriented vocabulary the ID *is* the byte, so use it directly
            // and let `incomplete_tail_len` stitch the codepoint back together.
            Err(rci_tokenizer::TokenizerError::InvalidUtf8) => u8::try_from(token)
                .map(|byte| vec![byte])
                .map_err(|_| StreamError::UnknownToken(token)),
            Err(_) => Err(StreamError::UnknownToken(token)),
        }
    }
}
