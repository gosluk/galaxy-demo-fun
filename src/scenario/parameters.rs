#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Number,
    Count,
    Choice(&'static [&'static str]),
}

#[derive(Clone, Copy)]
pub(crate) struct Parameter {
    pub label: &'static str,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub kind: Kind,
    pub flag: Option<&'static str>,
}

impl Parameter {
    pub const fn number(label: &'static str, default: f64, min: f64, max: f64, step: f64) -> Self {
        Self { label, default, min, max, step, kind: Kind::Number, flag: None }
    }

    pub const fn count(label: &'static str, default: f64, min: f64, max: f64, step: f64) -> Self {
        Self { kind: Kind::Count, ..Self::number(label, default, min, max, step) }
    }

    pub const fn unbounded_count(label: &'static str, default: f64, min: f64, step: f64) -> Self {
        Self::count(label, default, min, f64::INFINITY, step)
    }

    pub const fn choice(label: &'static str, default: f64, choices: &'static [&'static str]) -> Self {
        Self { kind: Kind::Choice(choices), ..Self::count(label, default, 0.0, (choices.len() - 1) as f64, 1.0) }
    }

    pub fn accepts(self, value: f64) -> bool {
        value.is_finite()
            && (self.min..=self.max).contains(&value)
            && (!matches!(self.kind, Kind::Count) || value < usize::MAX as f64)
            && (matches!(self.kind, Kind::Number) || value.fract() == 0.0)
    }

    pub const fn flag(mut self, flag: &'static str) -> Self {
        self.flag = Some(flag);
        self
    }
}

// A scenario declares each default and valid range once. The same declaration
// exposes fields to the picker and gives the initializer named, typed values.
macro_rules! scenario_parameters {
    ($($field:ident: $ty:ty = $spec:expr;)*) => {
        pub(super) struct Settings { $( pub(super) $field: $ty, )* }

        pub(super) const PARAMETERS: &[crate::scenario::Parameter] = &[$($spec,)*];

        impl Settings {
            pub(super) fn read(values: &[f64]) -> Self {
                let [$($field,)*] = values else { unreachable!("validated scenario settings") };
                Self { $($field: *$field as $ty,)* }
            }
        }
    };
}

pub(super) use scenario_parameters;
