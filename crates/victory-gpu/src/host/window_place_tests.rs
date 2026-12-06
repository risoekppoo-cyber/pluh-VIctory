use super::*;

#[test]
fn a_display_given_makes_a_borderless_window_that_covers_it() {
    // A secondary display left of the primary one: negative desktop coordinates.
    let display = RECT {
        left: -2560,
        top: 0,
        right: 0,
        bottom: 1440,
    };
    let place = window_place(3840, 2160, Some(display)).unwrap();
    assert_eq!(
        place,
        WindowPlace {
            style: WS_POPUP,
            x: -2560,
            y: 0,
            width: 2560,
            height: 1440,
        }
    );
}

#[test]
fn without_a_display_the_window_is_bordered_around_the_client_size() {
    let place = window_place(1920, 1080, None).unwrap();
    assert_eq!(place.style, WS_OVERLAPPEDWINDOW);
    assert_eq!((place.x, place.y), (CW_USEDEFAULT, CW_USEDEFAULT));
    // The border and title bar are added around the client area.
    assert!(place.width > 1920 && place.height > 1080);
}

#[test]
fn hidden_window_mode_defaults_off_and_parses_opt_in_values() {
    assert_eq!(hidden_window_mode_from(None), HiddenWindowMode::Off);
    assert_eq!(hidden_window_mode_from(Some("0")), HiddenWindowMode::Off);
    assert_eq!(hidden_window_mode_from(Some("1")), HiddenWindowMode::Offscreen);
    assert_eq!(hidden_window_mode_from(Some("offscreen")), HiddenWindowMode::Offscreen);
    assert_eq!(hidden_window_mode_from(Some("banner")), HiddenWindowMode::Banner);
}
