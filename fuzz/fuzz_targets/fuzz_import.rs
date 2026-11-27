#![no_main]
//! The audio ingest path is the untrusted-input surface: every decoder entry (FLAC, SLAC, MP3,
//! ADTS-AAC) takes bytes from a file or a microphone stream. A decoder panic on malformed input is
//! a denial of service, and an out-of-bounds read is worse; both are what this target looks for.
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Every entry returns Result<_, String>: an Err is the expected answer for garbage, a panic or
    // an abort is the finding.
    let _ = transcode::flac::decode(data);
    let _ = transcode::codec::decode(data);
    let _ = transcode::mp3::decode_pcm(data);
    let _ = transcode::aac::decode_pcm(data);
});
