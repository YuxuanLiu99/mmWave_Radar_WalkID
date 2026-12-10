%% collect_walk_pilot.m
clear; clc;

%% Configure the Infineon Radar SDK
sdk_root = getenv('INFINEON_RADAR_SDK_ROOT');
assert(isfolder(sdk_root), 'Set INFINEON_RADAR_SDK_ROOT to the radar SDK directory.');

addpath(fullfile(sdk_root, 'sdk', 'matlab', 'RadarSDKMEXWrapper'));
addpath(fullfile(sdk_root, 'libs', 'win32_x64'));

%% Record labels before acquisition
subject_id = strtrim(input('Anonymous subject label (letters only, e.g., PersonA): ', 's'));
trial_id = lower(strtrim(input('Speed and trial number (e.g., normal01): ', 's')));
walk_note = lower(strtrim(input('Walking direction (toward or away): ', 's')));

assert(~isempty(regexp(subject_id, '^[A-Za-z]+$', 'once')), ...
    'The subject label must contain only letters.');
assert(~isempty(regexp(trial_id, '^(slow|normal|fast)[0-9]+$', 'once')), ...
    'Enter slow, normal, or fast followed by the trial number.');
assert(any(strcmp(walk_note, {'toward', 'away'})), ...
    'Enter toward or away for the walking direction.');

input('Press Enter to start...', 's');
if contains(lower(walk_note), 'toward')
    pause(20);  % Time to reach the far starting point.
end

%% Pilot radar configuration
f_start = 59e9;
f_end   = 62.6e9;                 % 3.6 GHz bandwidth

sample_rate_Hz    = 2e6;
samples_per_chirp = 256;
chirps_per_frame  = 128;
num_frames        = 400;          % 16 seconds at 25 frames/s

rx_mask = 7;                   % Rx1, Rx2, Rx3
tx_mask = 1;                   % Tx1

chirp_repetition_time_s = 0.000200;  % 200 µs
frame_repetition_time_s = 0.04;      % 40 ms

oDevConf = DeviceConfig( ...
    sample_rate_Hz, rx_mask, tx_mask, ...
    31, 33, ...
    f_start, f_end, ...
    samples_per_chirp, chirps_per_frame, ...
    chirp_repetition_time_s, frame_repetition_time_s, ...
    80000, 500000, 0);

Dev = RadarDevice();

try
    Dev.set_config(oDevConf);

    % Discard startup frames
    for k = 1:10
        Dev.get_next_frame();
    end

    fprintf('Recording %s / %s: start walking now.\n', ...
        subject_id, trial_id);

    acquisition_timer = tic;

    fdata = Dev.get_next_frame();
    while isempty(fdata)
        fdata = Dev.get_next_frame();
    end

    assert(isequal(size(fdata), ...
        [3, chirps_per_frame, samples_per_chirp]), ...
        'Unexpected frame dimensions.');

    raw_data = zeros([size(fdata), num_frames], 'like', fdata);
    frame_time_s = zeros(num_frames, 1);

    raw_data(:,:,:,1) = fdata;
    frame_time_s(1) = toc(acquisition_timer);

    for frame_idx = 2:num_frames
        fdata = Dev.get_next_frame();
        while isempty(fdata)
            fdata = Dev.get_next_frame();
        end

        raw_data(:,:,:,frame_idx) = fdata;
        frame_time_s(frame_idx) = toc(acquisition_timer);

        if mod(frame_idx, 25) == 0
            fprintf('Collected %d/%d frames.\n', ...
                frame_idx, num_frames);
        end
    end

    clear Dev;

catch ME
    clear Dev;
    rethrow(ME);
end

frame_time_s = frame_time_s - frame_time_s(1);

%% Save raw data and all parameters needed for later processing
output_dir = getenv('WALKID_RECORDINGS_DIR');
if isempty(output_dir)
    repo_root = fileparts(fileparts(mfilename('fullpath')));
    output_dir = fullfile(repo_root, 'data', 'raw');
end
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

recorded_at = datestr(now, 'yyyymmdd_HHMMSS');

output_file = fullfile(output_dir, sprintf( ...
    'walk_%s_%s_%s_%s.mat', subject_id, trial_id, walk_note, recorded_at));

save(output_file, ...
    'raw_data', 'frame_time_s', ...
    'subject_id', 'trial_id', 'walk_note', 'recorded_at', ...
    'f_start', 'f_end', 'sample_rate_Hz', ...
    'samples_per_chirp', 'chirps_per_frame', ...
    'chirp_repetition_time_s', 'frame_repetition_time_s', ...
    'rx_mask', 'tx_mask', '-v7.3');

fprintf('\nSaved: %s\n', output_file);
fprintf('Data shape [Rx, chirp, sample, frame]: ');
disp(size(raw_data));
fprintf('Actual elapsed time: %.2f s\n', frame_time_s(end));
fprintf('Median frame interval: %.3f s\n', ...
    median(diff(frame_time_s)));
