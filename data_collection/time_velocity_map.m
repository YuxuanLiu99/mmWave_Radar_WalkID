function time_velocity_map(recording_path)
S = load(recording_path);

[Nrx, Nc, Ns, Nt] = size(S.raw_data);
range_bins = 5:min(100, floor(Ns/2));
time_velocity_power = zeros(Nc, Nt);

range_window = hann(Ns, 'periodic').';
doppler_window = hann(Nc, 'periodic');

for t = 1:Nt
    frame = double(squeeze(S.raw_data(1,:,:,t))); % Rx1: chirp × sample
    frame = frame - mean(frame, 2);

    X = fft(frame .* range_window, Ns, 2);
    X = X(:, range_bins);

    % 去除每个距离 bin 中跨 chirp 不变的成分
    X = X - mean(X, 1);

    D = fftshift(fft(X .* doppler_window, Nc, 1), 1);
    time_velocity_power(:,t) = sum(abs(D).^2, 2);
end

c = 299792458;
fc = (S.f_start + S.f_end)/2;
lambda = c/fc;

velocity_axis = (-Nc/2:Nc/2-1) ...
    * lambda/(2*Nc*S.chirp_repetition_time_s);

power_db = 10*log10( ...
    time_velocity_power/(max(time_velocity_power(:))+eps) + eps);

figure;
imagesc(S.frame_time_s, velocity_axis, power_db);
axis xy;
colormap turbo;
colorbar;
clim([-40 0]);
xlabel('Time (s)');
ylabel('Radial velocity (m/s)');
title('Time–velocity map');
end
