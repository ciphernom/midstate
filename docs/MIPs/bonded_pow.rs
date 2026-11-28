//! Proposed pure consensus arithmetic; no node, storage or crypto integration.
//! Candidate mainnet parameters, in base MDS units. Rust test vectors included.
pub const REGISTER_HEIGHT: u64 = 480_000;
pub const TAPER_HEIGHT: u64 = 550_000;
pub const FULL_HEIGHT: u64 = 679_600;
pub const WINDOW: u64 = 20_160;
pub const MIN_LOCK: u64 = 43_200;
pub const UNIT: u64 = 128 * (1u64 << 30);
pub const CAP: u64 = 263;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split { pub miner: u64, pub dividend: u64, pub unminted: u64 }

/// `height` is the candidate batch height (State.height in Midstate).
/// `bond` is None for unsigned blocks, or (value, inclusive count) for a
/// fully validated eligible bond. Callers must reject malformed authorization.
/// `eligible_value` is sampled before current-block registrations/delegations.
pub fn split(height: u64, scheduled: u64, bond: Option<(u64,u64)>,
             eligible_value: u128) -> Option<Split> {
    if scheduled > (1u64 << 30) { return None; }
    if let Some((v,n)) = bond {
        if v < UNIT || !v.is_power_of_two() || n == 0 || n > WINDOW ||
            eligible_value < v as u128 { return None; }
    }
    if height < TAPER_HEIGHT {
        return Some(Split{miner:scheduled,dividend:0,unminted:0});
    }
    let ramp=(FULL_HEIGHT-TAPER_HEIGHT) as u128;
    let elapsed=(height-TAPER_HEIGHT).min(FULL_HEIGHT-TAPER_HEIGHT) as u128;
    let s=scheduled as u128;
    let (a,b)=match bond {
        None => (ramp-elapsed,ramp),
        Some((v,n))=>{
            let den=UNIT as u128*n as u128;
            let num=den.min(CAP as u128*v as u128);
            (den*(ramp-elapsed)+num*elapsed,den*ramp)
        }
    };
    // With n <= 20,160 and scheduled <= 2^30 all products fit u128.
    let m=s*a/b;
    let lost=s-m;
    let d=if bond.is_some() && eligible_value != 0 {
        (lost*a/b).min(lost/2).min(s/4)
    }else{0};
    Some(Split{miner:m as u64,dividend:d as u64,unminted:(lost-d) as u64})
}

/// At candidate height h, prior block height p is in the quota window iff
/// h-W < p < h; caller adds 1 for the candidate. Never use wall-clock time.
pub fn in_prior_window(h:u64,p:u64)->bool { p<h && h-p<WINDOW }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn vectors(){
        let s=1_073_741_824;
        let v=UNIT;
        assert_eq!(split(FULL_HEIGHT,s,Some((v,263)),v as u128),Some(Split{miner:s,dividend:0,unminted:0}));
        assert_eq!(split(FULL_HEIGHT,s,Some((v,526)),v as u128),Some(Split{miner:536_870_912,dividend:268_435_456,unminted:268_435_456}));
        assert_eq!(split(FULL_HEIGHT,s,Some((v,1052)),v as u128),Some(Split{miner:268_435_456,dividend:201_326_592,unminted:603_979_776}));
        assert_eq!(split(FULL_HEIGHT,s,None,0),Some(Split{miner:0,dividend:0,unminted:s}));
        assert_eq!(split(TAPER_HEIGHT,s,None,0),Some(Split{miner:s,dividend:0,unminted:0}));
        assert_eq!(split(TAPER_HEIGHT+64_800,s,None,0),Some(Split{miner:s/2,dividend:0,unminted:s/2}));
        assert_eq!(split(FULL_HEIGHT,s,Some((v,0)),v as u128),None);
        assert_eq!(split(FULL_HEIGHT,s,Some((v,1)),0),None);
        assert!(in_prior_window(20_160,1)); assert!(!in_prior_window(20_160,0));
    }
    #[test] fn bounds(){
        for n in 1..=WINDOW {
            for s in [1,2,3,4,7,1<<29,1<<30] {
                let x=split(FULL_HEIGHT,s,Some((UNIT,n)),UNIT as u128).unwrap();
                assert_eq!(x.miner+x.dividend+x.unminted,s);
                assert!(x.dividend<=s/4 && x.dividend<= (s-x.miner)/2);
            }
        }
    }
}
