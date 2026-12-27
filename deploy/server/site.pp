# Puppet: desired state of the backend server (Ubuntu 24.04). Applied by release.sh; safe to run again.
$app = '/opt/signalsense'

package { ['docker.io', 'docker-compose-v2', 'amazon-ecr-credential-helper']:
  ensure => installed,
}

service { 'docker':
  ensure  => running,
  enable  => true,
  require => Package['docker.io'],
}

# Lets Docker pull from ECR with the server's IAM role; no password is stored
file { '/root/.docker':
  ensure => directory,
  mode   => '0700',
}
file { '/root/.docker/config.json':
  mode    => '0600',
  content => "{\"credHelpers\": {\"${facts['ecr_registry']}\": \"ecr-login\"}}\n",
}

# 2 GB swap so a memory spike slows the server down instead of killing the app
exec { 'swap':
  command => 'fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile && echo "/swapfile none swap sw 0 0" >> /etc/fstab',
  path    => ['/usr/sbin', '/usr/bin', '/sbin', '/bin'],
  provider => shell,
  creates => '/swapfile',
}

exec { 'app':
  command     => 'docker compose --env-file app.env pull -q && docker compose --env-file app.env up -d --remove-orphans --wait --wait-timeout 180 && docker image prune -af',
  cwd         => $app,
  path        => ['/usr/bin', '/bin'],
  environment => ['HOME=/root'],
  provider    => shell,
  timeout     => 900,
  require     => [Service['docker'], Exec['swap'], File['/root/.docker/config.json'],
                  Package['docker-compose-v2'], Package['amazon-ecr-credential-helper']],
}

# Every visitor run leaves files; delete live-run folders older than a day, keep the saved results
file { '/etc/cron.daily/signalsense-cleanup':
  mode    => '0755',
  content => "#!/bin/sh\ncd ${app} && docker compose --env-file app.env exec -T backend find /app/runs -mindepth 1 -maxdepth 1 -type d -name '2*' ! -name '*_camera_demo_*' -mmin +1440 -exec rm -rf {} +\n",
}
